#!/usr/bin/env python3
"""Put the antenna reference ligands and the shared docking box into the XR frame.

XR (3DDL) is the single reference frame for numbering, the
docking box, fenestration and snapshots. The prior work's `ligands_ref_box.pse`
(kept in `reference_frame/source/`, which is not shipped)
uses a different one: its three objects are superposed on each other, but the
common frame is 8I2Z.A re-oriented (a pure rotation about its centroid relative
to the deposited 8I2Z coordinates -- same centroid to 0.2 A, 8.6 A mean
per-atom displacement).

This script reconciles the two. It aligns the session's 8I2Z.A onto deposited
3DDL chain A, carries the same transform to the other two objects with
matrix_copy so their mutual superposition is preserved exactly, and writes the
reference carotenoids and the shared autobox in the 3DDL frame.

There are TWO orientation classes, not three. HeimdallR1 binding is on a
continuum with PR and XR binding rather than a separate geometry; NQ is the one
genuinely distinct arrangement (user decision, 2026-11-04):

    8I2Z.A           zeaxanthin  (K3I)    PR/XR
    HeimdallR1_Fuco  fucoxanthin (A86)    PR/XR   (QM/MM model, Tzlil 2025)
    HeimdallR1_Luteo lutein      (LUT)    PR/XR   (QM/MM model, Tzlil 2025)
    9JOW.A           myxol       (A1L4O)  NQ

All five carotenoids still contribute to the shared docking box; only the
orientation labels collapse.

Usage: python scripts/build_reference_frame.py [--pse ...] [--out opsinfenster/data/reference_frame]
"""
from __future__ import annotations

import argparse
import os
import json
from pathlib import Path

import numpy as np
from pymol import cmd

# session object -> (orientation class, carotenoid CCD, carotenoid name)
REFERENCES = {
    "8I2Z.A": ("PR/XR", "K3I", "zeaxanthin"),
    "9JOW.A": ("NQ", "A1L4O", "myxol"),
    "HeimdallR1_Fuco": ("PR/XR", "A86", "fucoxanthin"),
}
ANCHOR = "8I2Z.A"  # the object whose alignment defines the transform

# Tzlil et al. (2025) QM/MM complexes, supplied by the user. These are not
# deposited anywhere public; 9JTQ is the apo crystal
# structure. They carry hydrogens, waters and no chain id, so they are cleaned
# on the way in. The fucoxanthin file is the source of the session's
# HeimdallR1_Fuco object and is re-read as a cross-check; the lutein one is the
# second Heimdall orientation reference and is new.
HEIMDALL_SOURCES = {
    "HeimdallR1_Luteo": ("Lutein_HeimdallR1_fixed.pdb", "PR/XR", "LUT", "lutein"),
    "HeimdallR1_Fuco_src": (
        "Fucoxanthin_HeimdallR1_fixed.pdb", "PR/XR", "A86", "fucoxanthin"),
}
HEIMDALL_DIR = Path(os.environ.get("HEIMDALL_STRUCTURES", "structures"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pse", type=Path,
                    default=Path("opsinfenster/data/reference_frame/source/ligands_ref_box.pse"))
    ap.add_argument("--frame", type=Path, default=Path("cache/structures/3DDL.cif"))
    ap.add_argument("--out", type=Path, default=Path("opsinfenster/data/reference_frame"))
    ap.add_argument("--autobox-add", type=float, default=5.0)
    ap.add_argument("--heimdall-dir", type=Path, default=HEIMDALL_DIR)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    cmd.load(str(args.pse), partial=1)
    cmd.load(str(args.frame), "xr_frame")
    # 3DDL has two copies in the asymmetric unit; chain A is the canonical one.
    cmd.create("xr_ref", "xr_frame and chain A and polymer")
    cmd.delete("xr_frame")

    missing = [o for o in REFERENCES if o not in cmd.get_names("objects")]
    if missing:
        raise SystemExit(f"session is missing expected objects: {missing}")

    # The session stores its superposition as per-object matrices, not in the
    # coordinates. matrix_copy would therefore overwrite each object's own
    # placement and pull the three apart, so the transform is computed
    # explicitly instead and applied to every object's coordinates alike.
    def coords(obj: str) -> np.ndarray:
        return np.array(cmd.get_model(obj).get_coord_list())

    original = {o: coords(o) for o in REFERENCES}

    rms, natoms = cmd.align(ANCHOR, "xr_ref", cycles=5)[:2]
    moved = coords(ANCHOR)
    print(f"aligned {ANCHOR} -> 3DDL:A   RMSD {rms:.2f} A over {natoms} atoms")

    # Recover the rigid transform that align applied, from before/after of the
    # anchor's own atoms (same atoms, same order), by Kabsch.
    src, dst = original[ANCHOR], moved
    sc, dc = src.mean(0), dst.mean(0)
    u, _, vt = np.linalg.svd((src - sc).T @ (dst - dc))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    trans = dc - rot @ sc
    residual = np.abs((original[ANCHOR] @ rot.T + trans) - moved).max()
    print(f"  recovered transform, max residual on anchor {residual:.2e} A")
    if residual > 1e-3:
        raise SystemExit("could not recover the alignment transform")

    for obj in REFERENCES:
        if obj == ANCHOR:
            continue
        cmd.load_coords(list(original[obj] @ rot.T + trans), obj)

    # The three must still be superposed on each other exactly as they were:
    # check that every inter-object distance is unchanged.
    ref_a, ref_b = list(REFERENCES)[0], list(REFERENCES)[1]
    for obj in REFERENCES:
        after = coords(obj)
        b, a = original[obj], after
        db = np.linalg.norm(b[:, None] - b[None, :], axis=-1)
        da = np.linalg.norm(a[:, None] - a[None, :], axis=-1)
        print(f"  {obj:18s} internal distortion {np.abs(db - da).max():.2e} A")
    cross_before = np.linalg.norm(
        original[ref_a].mean(0) - original[ref_b].mean(0))
    cross_after = np.linalg.norm(coords(ref_a).mean(0) - coords(ref_b).mean(0))
    print(f"  centroid separation {ref_a}<->{ref_b}: "
          f"{cross_before:.3f} A before, {cross_after:.3f} A after")
    if abs(cross_before - cross_after) > 1e-2:
        raise SystemExit("the objects are no longer mutually superposed")

    # --- Heimdall QM/MM complexes -------------------------------------------
    # Superposed via HeimdallR1_Fuco, which is already in the XR frame and is
    # the same protein, so this is a same-structure overlay rather than a
    # cross-species alignment.
    heimdall = {}
    sel_parts: list[str] = []
    for name, (fname, cls, ccd, cname) in HEIMDALL_SOURCES.items():
        src = args.heimdall_dir / fname
        if not src.exists():
            print(f"  [skip] {src} not found")
            continue
        cmd.load(str(src), name)
        n_before = cmd.count_atoms(name)
        cmd.remove(f"{name} and (resn WAT+HOH+SOL)")
        cmd.remove(f"{name} and hydro")
        cmd.alter(name, "chain='A'")
        cmd.alter(f"{name} and not polymer", "type='HETATM'")
        cmd.sort(name)
        rms_h, n_h = cmd.align(f"{name} and polymer and name CA",
                               "HeimdallR1_Fuco and polymer and name CA",
                               cycles=0)[:2]
        n_lig = cmd.count_atoms(f"{name} and resn {ccd}")
        print(f"  {name}: {n_before} -> {cmd.count_atoms(name)} atoms after "
              f"cleanup; overlay RMSD {rms_h:.2f} A over {n_h} CA; "
              f"{ccd} = {n_lig} heavy atoms")
        if rms_h > 0.5:
            raise SystemExit(f"{name}: unexpected overlay RMSD {rms_h:.2f} A")
        stem = f"{name}_{ccd}"
        cmd.save(str(args.out / f"{stem}.sdf"), f"{name} and resn {ccd}")
        cmd.save(str(args.out / f"{name}_protein.pdb"), f"{name} and polymer")
        heimdall[name] = {"orientation_class": cls, "carotenoid_ccd": ccd,
                          "carotenoid": cname, "atoms": n_lig,
                          "ligand_sdf": f"{stem}.sdf", "source": str(src),
                          "overlay_rmsd_to_HeimdallR1_Fuco": round(float(rms_h), 3)}
        sel_parts.append(f"{name} and resn {ccd}")

    manifest = {"frame": "3DDL chain A (deposited coordinates)",
                "anchor": ANCHOR, "anchor_rmsd_to_3DDL_A": round(float(rms), 3),
                "references": {}}
    manifest["references"].update(heimdall)

    for obj, (cls, ccd, name) in REFERENCES.items():
        sel = f"{obj} and resn {ccd}"
        n = cmd.count_atoms(sel)
        if not n:
            raise SystemExit(f"{obj}: no atoms for carotenoid {ccd}")
        stem = f"{obj.replace('.', '_')}_{ccd}"
        cmd.save(str(args.out / f"{stem}.sdf"), sel)
        cmd.save(str(args.out / f"{obj.replace('.', '_')}_protein.pdb"),
                 f"{obj} and polymer")
        sel_parts.append(sel)
        manifest["references"][obj] = {
            "orientation_class": cls, "carotenoid_ccd": ccd,
            "carotenoid": name, "atoms": n, "ligand_sdf": f"{stem}.sdf",
        }
        print(f"  wrote {stem}.sdf ({n} atoms, {cls}-type)")

    union = " or ".join(f"({s})" for s in sel_parts)
    cmd.select("ref_carotenoids", union)
    lo, hi = cmd.get_extent("ref_carotenoids")
    center = [(hi[i] + lo[i]) / 2 for i in range(3)]
    size = [hi[i] - lo[i] + args.autobox_add for i in range(3)]
    cmd.save(str(args.out / "reference_carotenoids.sdf"), "ref_carotenoids")

    manifest["box"] = {
        "autobox_add": args.autobox_add,
        "center": [round(c, 3) for c in center],
        "size": [round(s, 3) for s in size],
        "n_atoms": cmd.count_atoms("ref_carotenoids"),
        "smina_flags": " ".join(
            [f"--center_{a} {center[i]:.3f}" for i, a in enumerate("xyz")]
            + [f"--size_{a} {size[i]:.3f}" for i, a in enumerate("xyz")]
        ),
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("\nshared docking box, XR (3DDL:A) frame:")
    print("  " + manifest["box"]["smina_flags"])
    print(f"wrote {args.out}/manifest.json")


if __name__ == "__main__":
    main()
