#!/usr/bin/env python3
"""Where does the PR-XR clade end? Identity of PR-XR references to out-groups.

PLAN.md section 5 step 3 proposes to call the PR-XR clade from "sequence identity
over the structural alignment". This script measures that quantity against real
out-group structures (BR, ASR, AR, channelrhodopsins, bestrhodopsin,
heliorhodopsin, schizorhodopsin, viral rhodopsin) -- and, as a control, the same
identity from an ordinary pairwise sequence alignment.

The two disagree badly for distant pairs: US-align optimises geometry, and in a
7TM bundle it can slide a helix by a turn, which leaves TM-score high while the
residue correspondence -- and therefore the identity -- is nonsense.
"""
from __future__ import annotations

import argparse
import csv
import re
import subprocess
import tempfile
from pathlib import Path

import gemmi
import numpy as np
from Bio import Align
from Bio.Align import substitution_matrices

PRXR = {
    "XR_3DDL": ("3DDL", "A"), "Kin4B8_8I2Z": ("8I2Z", "A"), "NM-R1_9JOU": ("9JOU", "A"),
    "NM-R3_9JOW": ("9JOW", "A"), "HeimdallR1_9JTQ": ("9JTQ", "A"), "psXR_9WFA": ("9WFA", "A"),
    "GR_6NWD": ("6NWD", "A"), "GPR_8CQC": ("8CQC", "A"), "BPR_4KNF": ("4KNF", "A"),
    "NaR_4XTL": ("4XTL", "A"), "IaXR_8JH0": ("8JH0", "A"),
}
OUTGROUP = {
    "BR_7Z09": ("7Z09", "A", "BR-like"), "ASR_1XIO": ("1XIO", "A", "XeR / BR-like"),
    "AR-I_5AWZ": ("5AWZ", "A", "fungal+chlorophyte (stands in for LR)"),
    "C1C2_3UG9": ("3UG9", "A", "channelrhodopsin"), "ChR2_6EID": ("6EID", "A", "channelrhodopsin"),
    "Bestrh_7PL9": ("7PL9", "A", "8TMs / bestrhodopsin-like (Tara-RRB family)"),
    "HeR_6SU3": ("6SU3", "A", "heliorhodopsin"), "SzR4_7E4G": ("7E4G", "A", "schizorhodopsin"),
    "OLPVR1_7AKX": ("7AKX", "A", "viral rhodopsin"),
}

# Local, not global. Two of the out-group chains are not single 7TM domains:
# bestrhodopsin 7PL9.A is 994 residues (tandem rhodopsin domains fused to a
# bestrophin). A global alignment of a 230-residue PR-XR against it shatters the
# query into ~29 fragments spread over the whole chain, cherry-picking identities
# from a large pool. Local alignment finds the one homologous domain instead.
ALIGNER = Align.PairwiseAligner(
    mode="local", open_gap_score=-11, extend_gap_score=-1,
    substitution_matrix=substitution_matrices.load("BLOSUM62"))


def chain_pdb(cif: Path, chain: str, out: Path) -> str:
    st = gemmi.read_structure(str(cif))
    st.setup_entities()
    st.remove_ligands_and_waters()
    st.remove_hydrogens()
    st.remove_alternative_conformations()
    model = st[0]
    for ch in list(model):
        if ch.name != chain:
            model.remove_chain(ch.name)
    if not len(model):
        raise ValueError(f"chain {chain} not found in {cif.name}")
    st.write_pdb(str(out))
    return gemmi.one_letter_code([r.name for r in model[chain]]).upper().replace("X", "")


def usalign(a: Path, b: Path) -> tuple[float, float, float, int]:
    out = subprocess.run(["USalign", str(a), str(b)],
                         capture_output=True, text=True, check=True).stdout
    tm = [float(x) for x in re.findall(r"TM-score=\s*([\d.]+)", out)]
    get = lambda p: (m.group(1) if (m := re.search(p, out)) else "nan")
    return (max(tm) if tm else float("nan"), float(get(r"RMSD=\s*([\d.]+)")),
            float(get(r"Seq_ID=n_identical/n_aligned=\s*([\d.]+)")),
            int(float(get(r"Aligned length=\s*(\d+)"))))


def seq_identity(a: str, b: str) -> tuple[float, float, float]:
    """Return (identity over the shorter chain, identity over the local alignment,
    coverage of the shorter chain).

    Three denominators, because two of them have a failure mode and the third is
    the one to threshold on:

    * ungapped columns only -- makes every gap free. NM-R1 vs bestrhodopsin reads
      40.8% this way, from a query shattered into 29 fragments across a 994-residue
      chain. Not computed here; recorded so the mistake is not repeated.
    * the local alignment length -- honest about gaps, but says nothing about how
      much of the protein matched. HeimdallR1 vs heliorhodopsin reads 42.9% over a
      28-residue fragment (11% coverage).
    * the shorter chain (`ident / min(len_a, len_b)`) -- a short hit cannot score
      high no matter how well it matches, which is what "same family?" needs.
    """
    aln = ALIGNER.align(a, b)[0]
    s1, s2 = str(aln[0]), str(aln[1])
    ident = sum(1 for x, y in zip(s1, s2) if x == y and x != "-")
    short = min(len(a), len(b))
    cov = sum(1 for x in s1 if x != "-") / short
    return ident / short, (ident / len(s1) if s1 else float("nan")), cov


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--structures", type=Path, default=Path("cache/structures"))
    ap.add_argument("-o", "--out", type=Path, default=Path("opsinfenster/data/clade_identity.tsv"))
    args = ap.parse_args()

    td = Path(tempfile.mkdtemp())
    paths, seqs = {}, {}
    for name, spec in {**{k: v[:2] for k, v in PRXR.items()},
                       **{k: v[:2] for k, v in OUTGROUP.items()}}.items():
        pid, ch = spec
        p = td / f"{name}.pdb"
        try:
            seqs[name] = chain_pdb(args.structures / f"{pid}.cif", ch, p)
            paths[name] = p
        except Exception as exc:  # noqa: BLE001
            print(f"SKIP {name}: {exc}")

    rows = []
    def pairs(aa, bb, same):
        for a in aa:
            for b in bb:
                if a == b or (same and a >= b) or a not in paths or b not in paths:
                    continue
                yield a, b

    for group, aa, bb, same in (("within_PRXR", PRXR, PRXR, True),
                                ("PRXR_vs_outgroup", PRXR, OUTGROUP, False)):
        for a, b in pairs(aa, bb, same):
            tm, rmsd, struct_id, aln = usalign(paths[a], paths[b])
            sid, sid_local, cov = seq_identity(seqs[a], seqs[b])
            rows.append(dict(group=group, a=a, b=b,
                             outgroup_family=OUTGROUP.get(b, ("", "", ""))[2],
                             len_a=len(seqs[a]), len_b=len(seqs[b]),
                             tm_score=round(tm, 3), rmsd=round(rmsd, 2), aligned=aln,
                             struct_aln_identity=round(struct_id, 3),
                             seq_identity=round(sid, 3),
                             seq_local_identity=round(sid_local, 3),
                             seq_aln_coverage=round(cov, 3),
                             disagreement=round(abs(sid - struct_id), 3)))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader(); w.writerows(rows)

    for g in ("within_PRXR", "PRXR_vs_outgroup"):
        sub = [r for r in rows if r["group"] == g]
        for col in ("seq_identity", "seq_local_identity", "struct_aln_identity"):
            v = np.array([r[col] for r in sub])
            print(f"{g:18s} {col:22s} n={len(v):3d} min={v.min():.3f} "
                  f"q25={np.percentile(v,25):.3f} median={np.median(v):.3f} "
                  f"q75={np.percentile(v,75):.3f} max={v.max():.3f}")
    wi = sorted(r["seq_identity"] for r in rows if r["group"] == "within_PRXR")
    og = sorted(r["seq_identity"] for r in rows if r["group"] == "PRXR_vs_outgroup")
    print(f"\nseq_identity: within-clade {wi[0]:.3f}-{wi[-1]:.3f}, "
          f"out-group {og[0]:.3f}-{og[-1]:.3f}")
    print(f"  separable: {'YES' if wi[0] > og[-1] else 'NO'} "
          f"(gap = {wi[0] - og[-1]:+.3f})")
    for thr in (0.30, 0.28, 0.26, 0.25, 0.24, 0.22, 0.20):
        fn = sum(1 for v in wi if v < thr)
        fp = sum(1 for v in og if v >= thr)
        print(f"  threshold {thr:.2f}: {fn:2d}/{len(wi)} within-clade missed, "
              f"{fp:2d}/{len(og)} out-group admitted")

    # The realistic test. A query is not compared with every reference at once;
    # it is assigned by its *nearest* reference. So, leave-one-out: for each
    # reference, its best identity to another reference, against the best identity
    # any out-group achieves to any reference.
    import collections
    bi, bo = collections.defaultdict(float), collections.defaultdict(float)
    for r in rows:
        v = r["seq_identity"]
        if r["group"] == "within_PRXR":
            bi[r["a"]] = max(bi[r["a"]], v); bi[r["b"]] = max(bi[r["b"]], v)
        else:
            bo[r["a"]] = max(bo[r["a"]], v); bo[r["b"]] = max(bo[r["b"]], v)
    print("\nnearest-reference (leave-one-out):")
    for n in sorted(PRXR):
        print(f"  {n:18s} in-clade={bi[n]:.3f}  out-group={bo[n]:.3f}  "
              f"margin={bi[n]-bo[n]:+.3f}")
    for n in sorted(OUTGROUP, key=lambda x: -bo[x]):
        print(f"  {n:18s} {'':9s}  best-to-reference={bo[n]:.3f}")
    lo, hi = min(bi[n] for n in PRXR), max(bo[n] for n in OUTGROUP)
    print(f"  lowest PR-XR {lo:.3f} vs highest out-group {hi:.3f} -> "
          f"{'separable' if lo > hi else 'NOT separable'} (gap {lo-hi:+.3f})")

    bad = [r for r in rows if r["disagreement"] > 0.10]
    print(f"\npairs where the two measures differ by >10 points: {len(bad)}/{len(rows)}")
    for r in sorted(bad, key=lambda r: -r["disagreement"])[:10]:
        print(f"  {r['a']:16s} {r['b']:14s} TM={r['tm_score']:.2f} "
              f"struct={r['struct_aln_identity']:.3f} seq={r['seq_identity']:.3f}")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
