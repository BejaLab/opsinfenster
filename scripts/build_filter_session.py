#!/usr/bin/env python3
"""A PyMOL session comparing the pose the interior-cis filter rejected with the one it
left in its place, for one structure and one orientation class.

Why psXR by default. The filter is not free: it also removes poses we would have liked.
psXR's AF3 model is a true antenna binder and one of the cleanest positive controls, and
its best PR/XR pose *was* the one closest to reference geometry of anything in the native
set -- lutein conformer c09, RMSD 1.32 A -- but that conformer's chain goes cis between
the two extreme chain methyls, so the pose is now unassigned. What replaces it scores
0.07 kcal/mol worse and sits 0.73 A further from the reference. Whether that trade is
worth making is a judgement about which error matters more, and it should be made by
looking at the two poses rather than at the two numbers.

Objects, all in the XR frame:

    psXR_model          the folded receptor the poses were docked into
    psXR_crystal_LUT    lutein as resolved in 9WFA -- ground truth
    REJECTED_...        the pose the filter removed, in red, with its worst interior
                        torsion drawn as a labelled dihedral
    KEPT_...            the pose that replaced it, in green, likewise
    9WFA_crystal        the crystal protein, for context, off by default

    python scripts/build_filter_session.py [--structure psXR] [--class PR/XR]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from opsinfenster import config, resources
from opsinfenster.dock import poses as P

MODEL_RECEPTORS = Path("analysis/exp_model_retinal/receptors")
# structure -> (protein, its crystal, that crystal's carotenoid file in the frame)
CRYSTAL = {"psXR": ("psXR", "9WFA", "9WFA_A_LUT.sdf"),
           "NM-R1": ("NM-R1", "9JOU", "9JOU_A_K3I.sdf"),
           "NM-R3": ("NM-R3", "9JOW", "9JOW_A_A1L4O.sdf"),
           "GR": ("GR", None, None),
           "HeimdallR1": ("HeimdallR1", None, "HeimdallR1_Fuco_src_A86.sdf"),
           "Kin4B8_WT": ("Kin4B8", "8I2Z", "8I2Z_A_K3I.sdf")}


def _best(df: pd.DataFrame, structure: str, cls: str) -> pd.Series | None:
    g = df[(df["structure"] == structure) & (df["source"] == "model")
           & (df["orientation"] == cls)]
    return None if g.empty else g.loc[g["minimizedAffinity"].idxmin()]


def _worst_interior(mol, backbone, anchor) -> tuple[float, list[int]] | None:
    """(angle, the four 0-based atom indices) of the interior torsion nearest cis."""
    match, _ = P.backbone_match(mol, backbone.pattern(), anchor)
    if match is None:
        return None
    xyz = mol.GetConformer().GetPositions()[list(match)]
    names = [n for n in P.MAIN_CHAIN if n in backbone.atom_names]
    lo, hi = names.index(P.SPAN[0]), names.index(P.SPAN[1])
    best = None
    for i in range(len(names) - 3):
        if i < lo or i + 3 > hi:
            continue
        quad = names[i:i + 4]
        t = P._dihedral(*(xyz[backbone.atom_names.index(n)] for n in quad))
        if best is None or abs(t) < abs(best[0]):
            best = (t, [match[backbone.atom_names.index(n)] for n in quad])
    return best


def _load_pose(cmd, sdf: Path, state: int, name: str, colour: str,
               backbone, anchor) -> None:
    tmp = f"__tmp_{name}"
    cmd.load(str(sdf), tmp, multiplex=0)
    cmd.create(name, tmp, source_state=state, target_state=1)
    cmd.delete(tmp)
    cmd.show_as("sticks", name)
    cmd.color(colour, name)
    cmd.set("stick_radius", 0.17, name)

    mol = P.read_sdf(sdf)[state - 1]
    w = _worst_interior(mol, backbone, anchor)
    if w is None:
        return
    angle, idx = w
    sel = [f"{name} and index {i + 1}" for i in idx]       # PyMOL index is 1-based
    cmd.dihedral(f"{name}_worst", *sel)
    cmd.set("dash_color", colour, f"{name}_worst")
    cmd.set("label_size", 16, f"{name}_worst")
    print(f"  {name}: worst interior torsion {angle:+.0f} deg")


def build(structure: str, cls: str, natives: Path, out: Path) -> None:
    from pymol import cmd

    cfg = config.load()
    backbone = P.Backbone.from_config(cfg["backbone"])
    anchor = np.asarray(cfg["anchor"]["xyz"], float)
    frame = resources.frame_dir()
    before = pd.read_csv(natives / "poses.tsv.gz", sep="\t")
    after = pd.read_csv(natives / "poses_rescored.tsv.gz", sep="\t")

    b, a = _best(before, structure, cls), _best(after, structure, cls)
    if b is None:
        raise SystemExit(f"{structure}: no {cls} pose before the filter")
    protein, xtal, xtal_sdf = CRYSTAL.get(structure, (structure, None, None))
    same = a is not None and (b["conformer"], b["pose"]) == (a["conformer"], a["pose"])

    cmd.reinitialize()
    rec = MODEL_RECEPTORS / f"{protein}__model__{structure}__ret+.pdb"
    cmd.load(rec, f"{protein}_model")
    cmd.show_as("cartoon", f"{protein}_model")
    cmd.color("deepteal", f"{protein}_model")
    cmd.set("cartoon_transparency", 0.6, f"{protein}_model")
    cmd.show("sticks", f"{protein}_model and resn LYR+RET and not hydro")
    cmd.color("slate", f"{protein}_model and resn LYR+RET and elem C")

    if xtal_sdf and (frame / xtal_sdf).is_file():
        cmd.load(frame / xtal_sdf, f"{protein}_crystal_{xtal_sdf.split('_')[-1][:-4]}")
        obj = cmd.get_names("objects")[-1]
        cmd.show_as("sticks", obj)
        cmd.color("yellow", obj)
        cmd.set("stick_radius", 0.22, obj)

    def tag(r, kind):
        return (f"{kind}_{r['ligand']}_c{int(r['conformer']):02d}_p{int(r['pose'])}"
                f"_rmsd{r['rmsd']:.2f}".replace(".", "p"))

    sdf = natives / "docking"
    name_b = tag(b, "REJECTED" if not same else "BEST")
    _load_pose(cmd, sdf / f"{protein}__model__{structure}__{b['ligand']}"
                          f"__c{int(b['conformer']):02d}.sdf",
               int(b["pose"]), name_b, "red" if not same else "palegreen", backbone, anchor)
    print(f"  {name_b}: {b['minimizedAffinity']:.2f} kcal/mol, rmsd {b['rmsd']:.2f}")

    if a is not None and not same:
        name_a = tag(a, "KEPT")
        _load_pose(cmd, sdf / f"{protein}__model__{structure}__{a['ligand']}"
                              f"__c{int(a['conformer']):02d}.sdf",
                   int(a["pose"]), name_a, "palegreen", backbone, anchor)
        print(f"  {name_a}: {a['minimizedAffinity']:.2f} kcal/mol, rmsd {a['rmsd']:.2f}, "
              f"interior {a['span_min_trans']:.0f} deg")
    elif a is None:
        print(f"  the filter left {structure} with no {cls} pose at all")

    if xtal and (frame / f"{xtal}_A_protein.pdb").is_file():
        cmd.load(frame / f"{xtal}_A_protein.pdb", f"{xtal}_crystal")
        cmd.show_as("cartoon", f"{xtal}_crystal")
        cmd.color("grey70", f"{xtal}_crystal")
        cmd.set("cartoon_transparency", 0.75, f"{xtal}_crystal")
        cmd.disable(f"{xtal}_crystal")

    cmd.load(frame / "XR_3DDL_numbering.pdb", "__frame")
    pos = cmd.get_atom_coords("__frame and resi 156 and name CA")
    cmd.delete("__frame")
    cmd.pseudoatom("xr156_CA", pos=pos)
    cmd.hide("everything", "xr156_CA")
    cmd.orient("polymer within 20 of xr156_CA")
    cmd.set("cartoon_side_chain_helper", 1)
    cmd.set("ray_opaque_background", 0)
    cmd.deselect()
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd.save(str(out))
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--structure", default="psXR")
    ap.add_argument("--orientation", default="PR/XR", dest="cls")
    ap.add_argument("--natives", type=Path, default=Path("analysis/exp_rigid_ensemble_v2"))
    ap.add_argument("-o", "--out", type=Path, default=None)
    args = ap.parse_args()
    out = args.out or Path("analysis") / f"{args.structure}_filter_comparison.pse"
    build(args.structure, args.cls, args.natives, out)


if __name__ == "__main__":
    main()
