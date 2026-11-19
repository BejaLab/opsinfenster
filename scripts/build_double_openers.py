#!/usr/bin/env python3
"""Build double-opener constructs: the XR 156 opener plus the XR 160 position.

Why a second substitution (2026-11-12, user). Of the 19 W/F156->G openers only the 7
XR-family ones read open; the 12 others gain the same +0.06 to +0.76 A and stay shut,
and `checks.tsv` names what stops them: the residue at **XR 160**, one helical turn
along TM5, which becomes the bottleneck in 7 of the 9 PR openers -- and in three of them
(ABL4, APR, Med12) was already the bottleneck before the 156 substitution, so the
aromatic at 156 was never the limiting residue there.

XR 160 separates the two classes completely over the 70 structures measured:

    binders (21)                T x10, G x10, A x1     -- never M, never C
    openers + wild types (38)   M x32, C x6            -- never T, G or A
    closed PR crystals (4)      M x3, C x1

and the T/G split is itself by family: the XR-family binders carry **T** (SrXR, Kin4B8,
psXR, GR, NM-R3, ActR-13023; AAP5-XR has A) and every proteorhodopsin antenna binder
carries **G** (NM-R1, KR1, EinA29G6, TsPR; HeimdallR1 too). So each construct is given
what its own family's binders have: **PR -> G, XR -> T**.

Only the XR family gets T; everything else in the PR-XR class gets G. **MACR gets G**:
8RSO is MACR, marine actinobacterial rhodopsin, a separate family of the PR-XR class and
*not* an actinorhodopsin (PLAN.md section 11). Actinorhodopsin (ActR-13023) is the
family-XR binder, and reading MACR as actinobacterial-therefore-XR is exactly the
conflation that note warns against. ESR is labelled PR-XR-like_rhodopsins_6 and carries
the PR signature at this turn (C160, W163), so it gets G too.

Every substitution is verified against the sequence before it is written, and the XR 160
position is found by **structural** mapping onto the repaired 3DDL reference, not by
pairwise sequence alignment -- the same precaution `build_negative_variants.py` takes,
for the same reason (the region sits in a loop and pairwise alignment misplaces it).

Usage: python scripts/build_double_openers.py [-o opsinfenster/data/af3/nonfenestrated_double.fasta]
"""

from __future__ import annotations

import argparse
import tempfile
import textwrap
from pathlib import Path

from opsinfenster import config, io, resources, tools
from opsinfenster.dock import prep

XR_POSITION = 160

# Which residue each family's own antenna binders carry at XR 160. The XR family carries
# T; every other family of the PR-XR class whose binders are known carries G. MACR is one
# of those others -- a family of its own, not an actinorhodopsin (PLAN.md section 11).
TARGET = {"XR": "T", "PR": "G", "MACR": "G", "PR-XR-like_rhodopsins_6": "G"}

# The AlphaFold 3 run each opener model lives in.
RUNS = ("af3_opsinfenster", "af3_opsinfenster_refs")

# The FASTAs the opener sequences come from, in search order.
SOURCES = ("nonfenestrated_opened.fasta", "references.fasta", "crystal_constructs.fasta")


def read_fasta(path: Path) -> dict[str, tuple[str, str]]:
    """name -> (header remainder, sequence)."""
    out, name, head, seq = {}, None, "", []
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            if name:
                out[name] = (head, "".join(seq))
            parts = line[1:].split(None, 1)
            name, head, seq = parts[0], (parts[1] if len(parts) > 1 else ""), []
        elif line.strip():
            seq.append(line.strip())
    if name:
        out[name] = (head, "".join(seq))
    return out


def family(header: str) -> str:
    """The family label the FASTA header carries, e.g. `XR | Q8GZE7 | ...`."""
    return header.split("|")[0].strip()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--out", type=Path,
                    default=Path("opsinfenster/data/af3/nonfenestrated_double.fasta"))
    args = ap.parse_args()

    cfg = config.load()
    usalign = tools.require(tools.probe(cfg["tools"]), "usalign")
    frame = io.read_structure(resources.frame_dir() / "XR_3DDL_numbering.pdb")
    af3 = resources.data_path("af3")

    seqs: dict[str, tuple[str, str]] = {}
    for src in SOURCES:
        for name, entry in read_fasta(af3 / src).items():
            seqs.setdefault(name, entry)

    models: dict[str, Path] = {}
    for run in RUNS:
        models.update(resources.af3_models(run))

    openers = sorted(n for n in models
                     if not n.endswith("_WT") and n[-1] == "G" and n[-2].isdigit()
                     and n in seqs)
    td = Path(tempfile.mkdtemp(prefix="opsinfenster-double-"))

    records, skipped = [], []
    for name in openers:
        header, seq = seqs[name]
        fam = family(header)
        target = TARGET.get(fam)
        if target is None:
            skipped.append(f"{name}: no XR 160 target for family {fam!r}")
            continue

        _, aln = prep.prepare(models[name], td / f"{name}.pdb", frame, usalign,
                              keep_retinal=bool(cfg["docking"]["keep_retinal"]))
        at = aln.mapping().get(XR_POSITION)
        if at is None:
            skipped.append(f"{name}: nothing aligned to XR {XR_POSITION}")
            continue
        if not 1 <= at.num <= len(seq):
            skipped.append(f"{name}: XR {XR_POSITION} maps to {at.num}, outside the sequence")
            continue
        if seq[at.num - 1] != at.aa:
            skipped.append(f"{name}: sequence has {seq[at.num - 1]}{at.num}, "
                           f"the structure has {at.aa}{at.num}")
            continue
        if at.aa == target:
            skipped.append(f"{name}: already {target} at XR {XR_POSITION}")
            continue

        sub = f"{at.aa}{at.num}{target}"
        double = f"{name}_{sub}"
        records.append((double, f"{header} | DOUBLE {sub} (XR {XR_POSITION}, family {fam})",
                        seq[:at.num - 1] + target + seq[at.num:]))
        print(f"{double:26s} {fam:28s} {sub}", flush=True)

    for line in skipped:
        print(f"[skip] {line}")
    if not records:
        raise SystemExit("no constructs built")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(
        f">{n} {h}\n" + "\n".join(textwrap.wrap(s, 60)) + "\n" for n, h, s in records))
    print(f"\nwrote {args.out}: {len(records)} double openers")


if __name__ == "__main__":
    main()
