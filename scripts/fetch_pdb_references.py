#!/usr/bin/env python3
"""Collect candidate reference structures for opsinfenster from the PDB.

This is the "once" in building the reference data: it queries the RCSB search and data
APIs, filters to microbial rhodopsin chains, and writes a candidate table that
a maintainer then curates by hand into opsinfenster/data/reference_structures.tsv.

It is NOT run at analysis time. opsinfenster has no network dependency.

Two searches are unioned, because neither is sufficient on its own:

  1. Pfam PF01036 (Bac_rhodopsin) annotation. Misses recent depositions whose
     Pfam annotation has not propagated yet -- as of 2026-11-04 that includes
     8I2Z, 9JOU/9JOV/9JOW, 9JTQ and 9WFA, i.e. nearly every antenna structure
     we actually care about.
  2. Entries containing RET or LYR. Catches those, at the cost of also
     catching animal opsins and soluble retinoid-binding proteins, which the
     filter below removes.

Usage:  python scripts/fetch_pdb_references.py [--cache cache/pdb]
"""
from __future__ import annotations

import argparse
import json
import sys
import ssl
import time
import urllib.request
from pathlib import Path

try:  # conda envs often leave OpenSSL without a default CA path
    import certifi

    _SSL_CTX = ssl.create_default_context(cafile=certifi.where())
except Exception:  # noqa: BLE001
    _SSL_CTX = None

SEARCH_URL = "https://search.rcsb.org/rcsbsearch/v2/query"
GRAPHQL_URL = "https://data.rcsb.org/graphql"

# Carotenoids seen bound to rhodopsins, CCD id -> common name.
CAROTENOIDS = {
    "SXN": "salinixanthin",
    "K3I": "zeaxanthin",
    "A1L4O": "myxol",
    "LUT": "lutein",
    "22B": "bacterioruberin",
    # not yet seen in a rhodopsin entry, but in the docking panel:
    "BCR": "beta-carotene",
    "XAT": "violaxanthin",
    "DD6": "diadinoxanthin",
    "LUX": "luteoxanthin",
}

# Entries reached through the RET/LYR search that are not microbial rhodopsins.
# Animal opsins and soluble retinoid carriers: same cofactor, different fold.
NON_MICROBIAL_UNIPROT = {
    "P02699", "P31356", "P04001", "P03999", "P0ABE7", "B1B1U5",  # animal opsins
    "P29373", "P50120", "P12271", "P06768",  # CRABP2, RBP2, RLBP1, CRBPII
}

# Microbial rhodopsins are bacterial, archaeal, algal or viral. Animal opsins and
# the soluble retinoid carriers that the RET/LYR search also returns are metazoan,
# so lineage separates them without depending on how a chain happens to be named.
# Naming is unreliable here: the apo Kin4B8 entry 7YTB is described simply as
# "Kin4B8", which no rhodopsin keyword matches.
EXCLUDED_LINEAGE = {"Metazoa"}


def _post(url: str, payload: dict, timeout: int = 180, retries: int = 4) -> dict:
    body = json.dumps(payload).encode()
    req = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}
    )
    last = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout,
                                        context=_SSL_CTX) as r:
                if r.status == 204:  # no hits
                    return {"total_count": 0, "result_set": []}
                return json.load(r)
        except Exception as exc:  # noqa: BLE001 - network, retry
            last = exc
            print(f"  retry {attempt + 1}: {exc}", file=sys.stderr)
            time.sleep(3)
    raise RuntimeError(f"request to {url} failed: {last}")


def search_entities() -> list[str]:
    def paged(query: dict) -> list[str]:
        q = {
            "query": query,
            "return_type": "polymer_entity",
            "request_options": {
                "paginate": {"start": 0, "rows": 10000},
                "results_verbosity": "compact",
            },
        }
        return _post(SEARCH_URL, q).get("result_set", [])

    pfam = paged(
        {
            "type": "terminal",
            "service": "text",
            "parameters": {
                "attribute": "rcsb_polymer_entity_annotation.annotation_id",
                "operator": "exact_match",
                "value": "PF01036",
            },
        }
    )
    retinal = paged(
        {
            "type": "terminal",
            "service": "text",
            "parameters": {
                "attribute": (
                    "rcsb_nonpolymer_entity_container_identifiers"
                    ".nonpolymer_comp_id"
                ),
                "operator": "in",
                "value": ["RET", "LYR"],
            },
        }
    )
    print(f"PF01036: {len(pfam)} entities; RET/LYR: {len(retinal)} entities")
    return sorted(set(pfam) | set(retinal)), set(pfam)


def expand_by_uniprot(accessions: list[str]) -> list[str]:
    """Every polymer entity sharing a UniProt accession with one we keep.

    The reference collection keeps all structures of a protein, and an apo structure
    with no retinal at all is invisible to both searches above.
    """
    q = {
        "query": {
            "type": "terminal",
            "service": "text",
            "parameters": {
                "attribute": (
                    "rcsb_polymer_entity_container_identifiers"
                    ".reference_sequence_identifiers.database_accession"
                ),
                "operator": "in",
                "value": accessions,
            },
        },
        "return_type": "polymer_entity",
        "request_options": {
            "paginate": {"start": 0, "rows": 10000},
            "results_verbosity": "compact",
        },
    }
    return _post(SEARCH_URL, q).get("result_set", [])


ENTITY_QUERY = """
query($ids:[String!]!){
  polymer_entities(entity_ids:$ids){
    rcsb_id
    rcsb_polymer_entity{ pdbx_description }
    entity_poly{ pdbx_seq_one_letter_code_can rcsb_sample_sequence_length }
    rcsb_entity_source_organism{
      ncbi_scientific_name ncbi_taxonomy_id
      taxonomy_lineage{ name }
    }
    rcsb_polymer_entity_container_identifiers{ auth_asym_ids uniprot_ids }
    entry{
      rcsb_id
      struct{ title }
      rcsb_entry_info{ resolution_combined experimental_method }
      rcsb_accession_info{ initial_release_date }
      nonpolymer_entities{ nonpolymer_comp{ chem_comp{ id name formula } } }
    }
  }
}"""


def fetch_metadata(entity_ids: list[str], batch: int = 40) -> list[dict]:
    out: list[dict] = []
    for i in range(0, len(entity_ids), batch):
        chunk = entity_ids[i : i + batch]
        data = _post(GRAPHQL_URL, {"query": ENTITY_QUERY, "variables": {"ids": chunk}})
        if "errors" in data:
            print(f"  graphql: {json.dumps(data['errors'])[:300]}", file=sys.stderr)
        out.extend(e for e in data["data"]["polymer_entities"] if e)
        print(f"  fetched {len(out)}/{len(entity_ids)}", file=sys.stderr)
        time.sleep(0.3)
    return out


def is_microbial_rhodopsin(ent: dict, pfam_ids: set[str]) -> bool:
    if ent["rcsb_id"] in pfam_ids:
        return True
    ids = ent.get("rcsb_polymer_entity_container_identifiers") or {}
    if set(ids.get("uniprot_ids") or []) & NON_MICROBIAL_UNIPROT:
        return False
    for src in ent.get("rcsb_entity_source_organism") or []:
        lineage = {t["name"] for t in (src or {}).get("taxonomy_lineage") or []}
        if lineage & EXCLUDED_LINEAGE:
            return False
    length = (ent.get("entity_poly") or {}).get("rcsb_sample_sequence_length") or 0
    return 180 <= length <= 400


def row_for(ent: dict) -> dict:
    entry = ent["entry"]
    ids = ent.get("rcsb_polymer_entity_container_identifiers") or {}
    org = (ent.get("rcsb_entity_source_organism") or [{}])[0] or {}
    info = entry.get("rcsb_entry_info") or {}
    comps = {
        n["nonpolymer_comp"]["chem_comp"]["id"]
        for n in (entry.get("nonpolymer_entities") or [])
    }
    found = sorted(comps & set(CAROTENOIDS))
    resolution = (info.get("resolution_combined") or [None])[0]
    return {
        "pdb_id": entry["rcsb_id"],
        "entity_id": ent["rcsb_id"].split("_")[-1],
        "auth_chains": ",".join(ids.get("auth_asym_ids") or []),
        "uniprot": ",".join(ids.get("uniprot_ids") or []),
        "description": (ent.get("rcsb_polymer_entity") or {}).get("pdbx_description")
        or "",
        "organism": org.get("ncbi_scientific_name") or "",
        "taxid": org.get("ncbi_taxonomy_id") or "",
        "length": (ent.get("entity_poly") or {}).get("rcsb_sample_sequence_length")
        or "",
        "method": info.get("experimental_method") or "",
        "resolution": f"{resolution:.2f}" if resolution else "",
        "released": (entry.get("rcsb_accession_info") or {}).get(
            "initial_release_date", ""
        )[:10],
        "has_retinal": "yes" if comps & {"RET", "LYR"} else "no",
        "carotenoid_ccd": ",".join(found),
        "carotenoid": ",".join(CAROTENOIDS[c] for c in found),
        "title": (entry.get("struct") or {}).get("title") or "",
    }


COLUMNS = [
    "pdb_id", "entity_id", "auth_chains", "uniprot", "description", "organism",
    "taxid", "length", "method", "resolution", "released", "has_retinal",
    "carotenoid_ccd", "carotenoid", "title",
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=Path("cache/pdb"))
    ap.add_argument("--out", type=Path, default=Path("opsinfenster/data/pdb_candidates.tsv"))
    ap.add_argument("--refresh", action="store_true", help="ignore cached metadata")
    args = ap.parse_args()

    args.cache.mkdir(parents=True, exist_ok=True)
    meta_path = args.cache / "candidate_meta.json"
    pfam_path = args.cache / "pfam_entities.json"

    if meta_path.exists() and pfam_path.exists() and not args.refresh:
        meta = json.loads(meta_path.read_text())
        pfam_ids = set(json.loads(pfam_path.read_text()))
        print(f"using cached metadata: {len(meta)} entities")
    else:
        entity_ids, pfam_ids = search_entities()
        meta = fetch_metadata(entity_ids)
        # second pass: pull in every other entry of the proteins we kept
        accessions = sorted({
            a
            for e in meta
            if is_microbial_rhodopsin(e, pfam_ids)
            for a in ((e.get("rcsb_polymer_entity_container_identifiers") or {})
                      .get("uniprot_ids") or [])
        })
        if accessions:
            extra = sorted(set(expand_by_uniprot(accessions)) - set(entity_ids))
            print(f"UniProt expansion over {len(accessions)} accessions: "
                  f"{len(extra)} further entities")
            if extra:
                meta.extend(fetch_metadata(extra))
        meta_path.write_text(json.dumps(meta, indent=1))
        pfam_path.write_text(json.dumps(sorted(pfam_ids), indent=0))

    kept = [row_for(e) for e in meta if is_microbial_rhodopsin(e, pfam_ids)]
    kept.sort(key=lambda r: (r["carotenoid"] == "", r["organism"], r["pdb_id"]))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as fh:
        fh.write("\t".join(COLUMNS) + "\n")
        for r in kept:
            fh.write("\t".join(str(r[c]) for c in COLUMNS) + "\n")

    n_car = sum(1 for r in kept if r["carotenoid"])
    print(
        f"wrote {args.out}: {len(kept)} chains from "
        f"{len({r['pdb_id'] for r in kept})} entries, {n_car} with a carotenoid"
    )


if __name__ == "__main__":
    main()
