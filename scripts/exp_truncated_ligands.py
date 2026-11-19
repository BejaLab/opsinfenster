#!/usr/bin/env python3
"""Does the distal half of a carotenoid earn its place in the docking?

The orientation call is defined on ring A plus the chain to C6'; everything past C6' is
docked but never scored on. It contributes 4-15 % of the intermolecular score in the
eight real complexes (median 8.4 %, `scripts/measure_distal_contribution.py`), which is
small against the total and *not* small against the margins the class calls turn on
(0.20-1.49 kcal/mol). So the question is settled by re-running the native pairs with the
distal half removed and comparing the calls, not by the size of the number.

Which end is kept is not a guess. In every reference complex the ring nearest the
retinal anchor is the one the descriptor matches, and that is: the beta ring for lutein
(C5=C6 1.33-1.35 A against C4-C5 1.50, in both lutein complexes), the 5,6-epoxy ring for
fucoxanthin, and the keto ring for salinixanthin (7.6 A from the anchor, against 26.3 A
for its sugar). Truncation also removes the end-to-end ambiguity altogether: a truncated
carotenoid has one ring, so there is only one way to match it.

Two stages, as for `scripts/dock_on_server.py`:

    python scripts/exp_truncated_ligands.py prepare -o OUT
    <run the printed bio.sh command>
    python scripts/exp_truncated_ligands.py collect -o OUT

`collect` compares every pair with the full-ligand run it mirrors.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
from collections import deque
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger

from opsinfenster import config, resources, tools
from opsinfenster.dock import confs, pipeline, poses, run, select

BIO = next(Path.home().glob(".claude/skills/synced/*/bejabioinfo/scripts/bio.sh"))
BUNDLE = Path("build/smina-bundle")
FULL = Path("analysis/exp_rigid_ensemble_v2/poses.tsv.gz")

# protein, source, structure, its own antenna -- the same twelve as exp_rigid_ensemble.py
NATIVE = [("Kin4B8", "crystal", "8I2Z", "ZEA"), ("Kin4B8", "model", "Kin4B8_WT", "ZEA"),
          ("psXR", "crystal", "9WFA", "LUT"), ("psXR", "model", "psXR", "LUT"),
          ("NM-R1", "crystal", "9JOU", "ZEA"), ("NM-R1", "model", "NM-R1", "ZEA"),
          ("GR", "crystal", "6NWD", "ECHI"), ("GR", "model", "GR", "ECHI"),
          ("HeimdallR1", "crystal", "9JTQ", "FUCO"), ("HeimdallR1", "model", "HeimdallR1", "FUCO"),
          ("NM-R3", "crystal", "9JOW", "MYXOL"), ("NM-R3", "model", "NM-R3", "MYXOL")]

def truncate(mol: Chem.Mol, match: tuple[int, ...], spec: confs.ChainSpec) -> Chem.Mol:
    """The descriptor plus its proximal substituents: everything past C6' removed."""
    names = dict(zip(spec.backbone.atom_names, match))
    desc, c6p = set(match), names["C6'"]
    drop = set()
    for a in range(mol.GetNumAtoms()):
        if a in desc:
            continue
        q, seen, hit = deque([a]), {a}, None
        while q and hit is None:
            x = q.popleft()
            for nb in mol.GetAtomWithIdx(x).GetNeighbors():
                j = nb.GetIdx()
                if j in desc:
                    hit = j
                    break
                if j not in seen:
                    seen.add(j)
                    q.append(j)
        if hit == c6p:
            drop.add(a)
    em = Chem.RWMol(mol)
    for a in sorted(drop, reverse=True):
        em.RemoveAtom(a)
    out = em.GetMol()
    Chem.SanitizeMol(out)
    return out


def _ring_score(frag: Chem.Mol) -> tuple:
    """Rank a truncation's ring: prefer a conjugated (beta-type) ring, then an epoxide.

    Lutein's two ends differ only in where the ring double bond sits, and both reference
    complexes put the conjugated one next to retinal; echinenone's plain beta end is the
    one we want (its keto end is canthaxanthin's, already in the panel); fucoxanthin's
    retinal-end ring is the epoxide.
    """
    ri = frag.GetRingInfo()
    best = (0, 0, 0)
    for ring in ri.AtomRings():
        atoms = set(ring)
        conj = any(b.GetBondType() == Chem.BondType.DOUBLE and b.GetBeginAtomIdx() in atoms
                   and b.GetEndAtomIdx() in atoms and b.GetIsConjugated()
                   for b in frag.GetBonds())
        epox = any(frag.GetAtomWithIdx(a).GetSymbol() == "O" for a in ring)
        keto = sum(1 for a in ring for nb in frag.GetAtomWithIdx(a).GetNeighbors()
                   if nb.GetSymbol() == "O" and frag.GetBondBetweenAtoms(
                       a, nb.GetIdx()).GetBondType() == Chem.BondType.DOUBLE)
        best = max(best, (int(conj), int(epox), -keto))
    return best


def truncated_ligand(name: str, spec: confs.ChainSpec) -> Chem.Mol:
    mol = Chem.MolFromMolFile(str(resources.data_path("ligands", f"{name}.sdf")))
    if mol is None:
        raise ValueError(f"{name}: will not parse with bond orders")
    Chem.AssignStereochemistryFrom3D(mol)
    seen = {}
    for match in mol.GetSubstructMatches(spec.backbone.pattern(), uniquify=False,
                                         maxMatches=100000):
        frag = truncate(mol, match, spec)
        seen[Chem.MolToSmiles(frag)] = frag
    if not seen:
        raise ValueError(f"{name}: the backbone SMARTS does not match")
    return max(seen.values(), key=_ring_score)


def stage_prepare(args) -> None:
    RDLogger.DisableLog("rdApp.*")
    cfg = config.load(args.config)
    found = tools.probe(cfg["tools"])
    obabel = tools.require(found, "obabel")
    spec = confs.ChainSpec.from_config(cfg)
    envelope = confs.Envelope.from_config(cfg["ensemble"]["envelope"])
    out = Path(args.out)
    (out / "ligands").mkdir(parents=True, exist_ok=True)
    (out / "conformers").mkdir(parents=True, exist_ok=True)

    ligands = sorted({lig for *_, lig in NATIVE})
    ens = {}
    for lig in ligands:
        frag = truncated_ligand(lig, spec)
        path = out / "ligands" / f"{lig}.sdf"
        Chem.MolToMolFile(frag, str(path))
        full = poses.read_sdf(resources.data_path("ligands", f"{lig}.sdf"))[0]
        mol, picked = confs.generate(path, spec, envelope, int(cfg["ensemble"]["n_confs"]),
                                     int(cfg["ensemble"]["keep"]),
                                     int(cfg["ensemble"]["seed"]))
        if not picked:
            raise RuntimeError(f"{lig}: no truncated conformer inside the envelope")
        paths = [confs.write_rigid_pdbqt(mol, c.cid, out / "conformers" / f"{lig}__c{j:02d}.pdbqt",
                                         obabel, spec) for j, c in enumerate(picked)]
        tors = {p: int(p.read_text().rsplit("TORSDOF", 1)[1].strip()) for p in paths}
        ens[lig] = paths
        print(f"{lig}: {full.GetNumAtoms()} atoms -> {frag.GetNumAtoms()}, "
              f"{len(picked)} conformers, TORSDOF {sorted(set(tors.values()))}", flush=True)

    box = pipeline.FrameData.load(cfg).box
    params = run.DockParams.from_config(cfg["docking"])
    recs = Path(args.receptors)
    cmds, pairs = [], []
    for protein, source, structure, lig in NATIVE:
        rec = recs / f"{protein}__{source}__{structure}__ret+.pdb"
        if not rec.is_file():
            print(f"[skip] {rec} missing")
            continue
        tag0 = f"{protein}__{source}__{structure}"
        (out / "receptors").mkdir(exist_ok=True)
        (out / "receptors" / rec.name).write_bytes(rec.read_bytes())
        for j, pq in enumerate(ens[lig]):
            tag = f"{tag0}__{lig}__c{j:02d}"
            cmds.append(" ".join(shlex.quote(str(x)) for x in [
                "./smina-bundle/smina", "-r", f"receptors/{rec.name}",
                "-l", f"conformers/{pq.name}", "-o", f"poses/{tag}.sdf", *box.smina_args(),
                "--exhaustiveness", params.exhaustiveness, "--num_modes", params.num_modes,
                "--seed", 1, "--cpu", args.threads]) + f" > logs/{tag}.log 2>&1")
            pairs.append({"protein": protein, "source": source, "structure": structure,
                          "ligand": lig, "conformer": j, "tag": tag})

    job = subprocess.run(["bash", str(BIO), "new", args.label], check=True, text=True,
                         capture_output=True).stdout.strip()
    (out / "server").mkdir(exist_ok=True)
    (out / "server" / "cmds.txt").write_text("\n".join(cmds) + "\n")
    (out / "server" / "pairs.json").write_text(json.dumps({"job": job, "pairs": pairs}))
    for p in ("receptors", "conformers", "server/cmds.txt"):
        subprocess.run(["bash", str(BIO), "put", job, str(out / p)], check=True)
    subprocess.run(["bash", str(BIO), "put", job, str(BUNDLE)], check=True)
    subprocess.run(["bash", str(BIO), "run", job, "mkdir -p poses logs"], check=True)
    print(f"\njob {job}: {len(cmds)} docking runs\n")
    print(f"  bash {BIO} run --log smina {job} "
          f"'xargs -P {args.jobs} -I CMD sh -c CMD < cmds.txt; echo done'")


def stage_collect(args) -> None:
    RDLogger.DisableLog("rdApp.*")
    cfg = config.load(args.config)
    out = Path(args.out)
    meta = json.loads((out / "server" / "pairs.json").read_text())
    subprocess.run(["bash", str(BIO), "get", meta["job"], "poses", "-C", str(out / "docking")],
                   check=True)
    data = pipeline.FrameData.load(cfg)
    max_rmsd = float(cfg["selection"]["max_orientation_rmsd"])
    margin = float(cfg["selection"]["min_margin"])

    byq = {}
    for p in sorted((out / "docking" / "poses").glob("*.sdf")):
        protein, source, structure, lig, conf = p.stem.rsplit("__", 4)
        ms = poses.read_sdf(p)
        if not ms:
            continue
        sc = poses.score_poses(ms, data.references, data.backbone, data.anchor, ligand=lig)
        a = select.assign_orientations(sc, max_rmsd)
        a["conformer"] = int(conf.removeprefix("c"))
        byq.setdefault((protein, source, structure, lig), []).append(a)

    full = pd.read_csv(FULL, sep="\t") if FULL.is_file() else None
    rows = []
    for (protein, source, structure, lig), frames in sorted(byq.items()):
        df = pd.concat(frames, ignore_index=True)
        rep = select.class_report(df)
        s = select.call_summary(rep, margin)
        row = {"protein": protein, "source": source, "structure": structure, "ligand": lig,
               "n_poses": len(df), "top": s["top"], "margin": s["margin"],
               "separated": s["separated"],
               "best_affinity": rep.best_affinity.iloc[0] if not rep.empty else None,
               "best_rmsd": df.rmsd.min()}
        if full is not None:
            g = full[(full.protein == protein) & (full.source == source) &
                     (full.ligand == lig)]
            if not g.empty:
                frep = select.class_report(g)
                fs = select.call_summary(frep, margin)
                row.update({"full_top": fs["top"], "full_margin": fs["margin"],
                            "full_separated": fs["separated"],
                            "full_best_affinity": frep.best_affinity.iloc[0],
                            "full_best_rmsd": g.rmsd.min(), "full_n_poses": len(g)})
        rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv(out / "comparison.tsv", sep="\t", index=False)
    pd.set_option("display.width", 220)
    print(res.round(2).to_string(index=False))
    print(f"\nwrote {out}/comparison.tsv")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    for name in ("prepare", "collect"):
        s = sub.add_parser(name)
        s.add_argument("-o", "--out", type=Path, default=Path("analysis/exp_truncated"))
        s.add_argument("-c", "--config", type=Path, default=None)
        if name == "prepare":
            s.add_argument("--receptors", type=Path,
                           default=Path("analysis/exp_model_retinal/receptors"))
            s.add_argument("--label", default="truncated")
            s.add_argument("--jobs", type=int, default=8)
            s.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    (stage_prepare if args.stage == "prepare" else stage_collect)(args)


if __name__ == "__main__":
    main()
