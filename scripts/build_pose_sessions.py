#!/usr/bin/env python3
"""Two PyMOL sessions for reading docked carotenoid poses by eye, in the XR frame.

Why look. The orientation classifier compares a pose against reference antennae over a
32-atom descriptor and calls a winner only when the affinity gap clears 1.5 kcal/mol
(`dock/select.py`, measured on the 12 native pairs). On the double openers it clears
that floor in 2 of 20, and on the natives themselves it puts real PR/XR binders on the
NQ side by as much as 1.49. So the numbers do not settle the geometry and the poses have
to be looked at.

Two sessions, both with every object already superposed in the XR frame:

  double_opener_poses.pse   a few double openers, each carrying its best PR/XR pose and
                            its best NQ pose in the same pocket, so the two geometries
                            can be read against each other and against the real antennae.
  positive_control_poses.pse  native structures with a crystallographic antenna: the
                            docked pose next to the carotenoid actually seen in the
                            density, which is the only direct check of whether a docked
                            pose means anything.

Both sessions also carry `folded_WT_refs`: AlphaFold 3 models of wild types that have
the fenestration natively, with their docked poses and their crystallographic antenna
overlaid. They are the control that matters for reading the double openers, which are
models themselves -- a folded true binder reproduces reference geometry as well as its
own crystal does (psXR model 1.32 A vs crystal 1.65; NM-R1 model 1.70 vs 1.76), so
being a model is not what puts the double-opener poses out at 3.4-3.9 A.

Both also carry the two ends of the overlap, loaded but switched off:
`overlap_doubles_lowest_rmsd` (the double openers whose best pose comes closest to
reference geometry) and `overlap_binders_highest_rmsd` (the AF3 true binders whose best
pose comes furthest from it). The two distributions are far apart in the middle and do
overlap at the edges, and these are the cases that decide whether the gap means anything.

Poses whose chain goes cis between the two extreme chain methyls are rejected before
any of this (`selection.min_span_trans`), so what a session shows has a trans interior.

Colour: yellow = a crystallographic carotenoid (ground truth), green = the best pose
assigned PR/XR, orange = the best pose assigned NQ, grey = protein, teal = a folded
wild type.

Note on the references. **Every crystal here is a descriptor reference.** The frame
manifest lists eight: 3DDL.A, 8I2Z.A, 9JOU.A, 9JOV.A, 9JOW.A, 9WFA.A, HeimdallR1_Fuco_src
and HeimdallR1_Luteo. So scoring a crystal's own poses is circular for all of them, not
only for 9JOW, and the crystals are here to show what a real antenna looks like, not to
test the classifier. The AF3 models are not references, which is what makes
`folded_WT_refs` the honest control. Note also that seven of the eight references are
PR/XR and exactly one -- 9JOW.A -- is NQ, so an "NQ" assignment means "closest to 9JOW"
and nothing more.

    python scripts/build_pose_sessions.py [--doubles DIR] [--natives DIR] [-o analysis]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from opsinfenster import resources

# Double openers worth opening first: the clearest PR/XR and NQ leaners from each arm.
# signed margin, + = PR/XR leads (analysis/exp_double_openers/calls.tsv).
DOUBLES = [
    ("OR1_W157G_M161T",    "XR->T", "+1.05  strongest PR/XR leaner overall"),
    ("Tara76_F133G_M137G", "PR->G", "+0.20  best PR/XR leaner of the PR arm"),
    ("F1VXN1_W156G_M160T", "XR->T", "-1.40  most NQ-leaning of the XR arm"),
    ("GPR_F152G_C156G",    "PR->G", "-1.65  clears the floor, NQ"),
    ("RS29_F153G_C157G",   "PR->G", "-1.76  clears the floor, NQ"),
]

# Native positive controls: (structure, protein, ligand, note). Each has its own
# carotenoid resolved in the crystal, kept in the reference frame directory.
CONTROLS = [
    ("9WFA", "psXR",  "LUT",   "lutein, XR family; PR/XR by +2.46, the one clean separation"),
    ("9JOU", "NM-R1", "ZEA",   "zeaxanthin, a proteorhodopsin antenna; PR/XR by +0.21. NB its "
                               "deposited chain carries two cis double bonds in the primed half"),
    ("9JOW", "NM-R3", "MYXOL", "myxol, the only NQ reference there is"),
]

# Folded wild types that carry the fenestration natively: AlphaFold 3 models of real
# antenna binders, one per arm. They are the control the crystals cannot be. Every
# crystal in the frame is also a descriptor reference, so scoring its own poses is
# circular; these models are not references. And the double openers are models too, so
# if a model of a true binder reproduces reference geometry then being a model is not
# what puts the double-opener poses out near the assignment cutoff.
#
# Their numbers are NOT written here: the interior-cis filter changes which pose is best
# for a given structure and class, so a literal here would go stale. The printed output
# and `pose_sessions_notes.txt` carry the measured values.
# (protein, structure, ligand, the crystal carotenoid to overlay, note)
FOLDED = [
    ("psXR", "psXR", "LUT", "9WFA_A_LUT.sdf",
     "AF3 model, XR family, native fenestration"),
    ("NM-R1", "NM-R1", "ZEA", "9JOU_A_K3I.sdf",
     "AF3 model, proteorhodopsin antenna; NQ never reached"),
]

# Where `scripts/exp_rigid_ensemble.py` took its receptors from.
MODEL_RECEPTORS = Path("analysis/exp_model_retinal/receptors")


def _poses(d: Path) -> pd.DataFrame:
    """A run's pose table, preferring one re-scored under the interior-cis filter."""
    f = d / "poses_rescored.tsv.gz"
    return pd.read_csv(f if f.is_file() else d / "poses.tsv.gz", sep="\t")

# The crystallographic carotenoid belonging to each folded model, where the reference
# frame has one. GR's crystal (6NWD) is not in the frame directory, so its model is shown
# without a ground-truth overlay.
MODEL_XTAL = {"psXR": "9WFA_A_LUT.sdf", "NM-R1": "9JOU_A_K3I.sdf",
              "NM-R3": "9JOW_A_A1L4O.sdf", "Kin4B8": "8I2Z_A_K3I.sdf",
              "HeimdallR1": "HeimdallR1_Fuco_src_A86.sdf"}

CRYSTAL = "yellow"
PRXR = "palegreen"
NQ = "orange"


def _pose(cmd, sdf: Path, state: int, name: str) -> bool:
    """Pull one model out of a multi-model SDF as its own single-state object."""
    if not sdf.is_file():
        print(f"[skip] {name}: no {sdf}")
        return False
    tmp = f"__tmp_{name}"
    cmd.load(str(sdf), tmp, multiplex=0)
    if state > cmd.count_states(tmp):
        print(f"[skip] {name}: pose {state} beyond {cmd.count_states(tmp)} states in {sdf.name}")
        cmd.delete(tmp)
        return False
    cmd.create(name, tmp, source_state=state, target_state=1)
    cmd.delete(tmp)
    return True


def _style_ligand(cmd, name: str, colour: str) -> None:
    cmd.show_as("sticks", name)
    cmd.color(colour, name)
    cmd.set("stick_radius", 0.17, name)


def _refs(cmd, frame: Path, names: list[str]) -> None:
    """SrXR, NM-R1 and NM-R3 with their crystallographic antennae."""
    for pdb, sdf, obj, lig, colour in [
        ("3DDL_A_protein.pdb", "3DDL_A_SXN.sdf", "ref_SrXR_3DDL", "ref_SXN_salinixanthin", "yellow"),
        ("9JOU_A_protein.pdb", "9JOU_A_K3I.sdf", "ref_NM-R1_9JOU", "ref_ZEA_NM-R1", "cyan"),
        ("9JOW_A_protein.pdb", "9JOW_A_A1L4O.sdf", "ref_NM-R3_9JOW", "ref_MYXOL_NM-R3", "magenta"),
    ]:
        cmd.load(frame / pdb, obj)
        cmd.load(frame / sdf, lig)
        cmd.show_as("cartoon", obj)
        cmd.color("grey80", obj)
        cmd.set("cartoon_transparency", 0.7, obj)
        _style_ligand(cmd, lig, colour)
        names += [obj, lig]
    cmd.group("refs", " ".join(names))


def _folded(cmd, natives: Path, frame: Path, receptors: Path) -> list[str]:
    """Folded WT binders with their docked poses and their crystallographic antenna."""
    poses = _poses(natives)
    groups = []
    for protein, structure, ligand, xtal, note in FOLDED:
        rec = receptors / f"{protein}__model__{structure}__ret+.pdb"
        if not rec.is_file():
            print(f"[skip] folded {protein}: no {rec}")
            continue
        prot = f"fold_{protein}"
        cmd.load(rec, prot)
        cmd.show_as("cartoon", prot)
        cmd.color("deepteal", prot)
        cmd.set("cartoon_transparency", 0.6, prot)
        cmd.show("sticks", f"{prot} and resn LYR+RET and not hydro")
        cmd.color("slate", f"{prot} and resn LYR+RET and elem C")
        members = [prot]

        if (frame / xtal).is_file():
            name = f"fold_{protein}_crystal_{ligand}"
            cmd.load(frame / xtal, name)
            _style_ligand(cmd, name, CRYSTAL)
            cmd.set("stick_radius", 0.22, name)
            members.append(name)

        q = poses[(poses["structure"] == structure) & (poses["source"] == "model")]
        for cls, colour, tag in [("PR/XR", PRXR, "PRXR"), ("NQ", NQ, "NQ")]:
            g = q[q["orientation"] == cls]
            if g.empty:
                print(f"[note] folded {protein}: no pose assigned {cls}")
                continue
            b = g.loc[g["minimizedAffinity"].idxmin()]
            name = f"fold_{protein}_{tag}_docked"
            sdf = (natives / "docking" /
                   f"{protein}__model__{structure}__{b['ligand']}__c{int(b['conformer']):02d}.sdf")
            if _pose(cmd, sdf, int(b["pose"]), name):
                _style_ligand(cmd, name, colour)
                members.append(name)
                print(f"  folded {protein:6s} {cls:5s} {b['ligand']:6s} "
                      f"{b['minimizedAffinity']:7.2f} kcal/mol  rmsd {b['rmsd']:.2f}")
        grp = f"folded_{protein}"
        cmd.group(grp, " ".join(members))
        groups.append(grp)
        print(f"  folded {protein}: {note}")
    if groups:
        cmd.group("folded_WT_refs", " ".join(groups))
    return groups


def _edges(cmd, doubles: Path, natives: Path, frame: Path, n: int) -> list[str]:
    """The two ends where the sets overlap: the double openers whose best-scoring pose
    comes closest to reference geometry, and the AF3 models of true binders whose best
    pose comes furthest from it.

    This is the honest version of the rmsd comparison. The distributions are far apart
    in the middle (median 3.39 against 2.12) but they do overlap at the edges, and the
    overlapping cases are the ones that decide whether the gap means anything. Their
    objects are named `edgeLO_` (double openers) and `edgeHI_` (true binders).
    """
    def top(d: pd.DataFrame, key: str) -> pd.DataFrame:
        a = d[d["orientation"].notna()]
        return a.loc[a.groupby([key, "orientation"])["minimizedAffinity"].idxmin()]

    dbl = _poses(doubles)
    nat = _poses(natives)
    lo = top(dbl, "query").nsmallest(n, "rmsd")
    hi = top(nat[nat["source"] == "model"], "structure").nlargest(n, "rmsd")

    groups = []
    for tag, rows, key in (("edgeLO", lo, "query"), ("edgeHI", hi, "structure")):
        members = []
        for r in rows.to_dict("records"):
            who, cls, lig = str(r[key]), r["orientation"], r["ligand"]
            short = who.split("_")[0]
            cl = "PRXR" if cls == "PR/XR" else "NQ"
            if tag == "edgeLO":
                rec = doubles / "receptors" / f"{who}.pdb"
                sdf = doubles / "docking" / "poses" / f"{who}__{lig}__c{int(r['conformer']):02d}.sdf"
            else:
                rec = MODEL_RECEPTORS / f"{r['protein']}__model__{who}__ret+.pdb"
                sdf = (natives / "docking" /
                       f"{r['protein']}__model__{who}__{lig}__c{int(r['conformer']):02d}.sdf")
            if not rec.is_file():
                print(f"[skip] {tag} {who}: no {rec}")
                continue
            prot = f"{tag}_{short}_{cl}_prot"
            cmd.load(rec, prot)
            cmd.show_as("cartoon", prot)
            cmd.color("grey60" if tag == "edgeLO" else "deepteal", prot)
            cmd.set("cartoon_transparency", 0.6, prot)
            cmd.show("sticks", f"{prot} and resn LYR+RET and not hydro")
            cmd.color("slate", f"{prot} and resn LYR+RET and elem C")
            members.append(prot)

            name = f"{tag}_{short}_{cl}_{lig}"
            if _pose(cmd, sdf, int(r["pose"]), name):
                _style_ligand(cmd, name, PRXR if cls == "PR/XR" else NQ)
                members.append(name)
            if tag == "edgeHI" and (x := MODEL_XTAL.get(r["protein"])) and (frame / x).is_file():
                xn = f"{tag}_{short}_crystal"
                if xn not in cmd.get_names("objects"):
                    cmd.load(frame / x, xn)
                    _style_ligand(cmd, xn, CRYSTAL)
                    cmd.set("stick_radius", 0.22, xn)
                    members.append(xn)
            print(f"  {tag} {who:20s} {cls:5s} {lig:6s} "
                  f"{r['minimizedAffinity']:7.2f} kcal/mol  rmsd {r['rmsd']:.2f}")
        if members:
            grp = ("overlap_doubles_lowest_rmsd" if tag == "edgeLO"
                   else "overlap_binders_highest_rmsd")
            cmd.group(grp, " ".join(members))
            for m in members:                      # loaded, off until asked for
                cmd.disable(m)
            cmd.disable(grp)
            groups.append(grp)
    return groups


def build_doubles(d: Path, out: Path, natives: Path, n_edge: int) -> None:
    from pymol import cmd

    cmd.reinitialize()
    poses = _poses(d)
    checks = pd.read_csv(d / "checks.tsv", sep="\t").set_index("query")
    pose_dir = d / "docking" / "poses"

    ref_names: list[str] = []
    _refs(cmd, resources.frame_dir(), ref_names)
    _folded(cmd, natives, resources.frame_dir(), MODEL_RECEPTORS)
    # the folded wild types are what this session is for comparing against, so they stay
    # on; the three crystallographic reference proteins are off until asked for, or six
    # cartoons overlap in the same groove and nothing is readable
    for obj in ref_names:
        cmd.disable(obj)
    cmd.disable("refs")
    _edges(cmd, d, natives, resources.frame_dir(), n_edge)

    made = []
    for query, arm, note in DOUBLES:
        prot = f"{query}_prot"
        pdb = d / "receptors" / f"{query}.pdb"
        if not pdb.is_file():
            print(f"[skip] {query}: no receptor at {pdb}")
            continue
        cmd.load(pdb, prot)
        cmd.show_as("cartoon", prot)
        cmd.color("grey60", prot)
        cmd.set("cartoon_transparency", 0.6, prot)

        members = [prot]
        row = checks.loc[query]

        # the two substituted positions and whatever still limits the route
        sites = []
        for col in ("xr156_query_number", "xr160_query_number"):
            if pd.notna(row.get(col)):
                sites.append(int(row[col]))
        if isinstance(row.get("bottleneck_residue"), str):
            digits = "".join(c for c in row["bottleneck_residue"].split(".")[0] if c.isdigit())
            if digits:
                sites.append(int(digits))
        if sites:
            sele = f"{prot} and resi {'+'.join(str(s) for s in sites)} and not hydro"
            cmd.show("sticks", sele)
            cmd.util.cnc(sele)
        cmd.show("sticks", f"{prot} and resn LYR and not hydro")   # the retinal
        cmd.color("slate", f"{prot} and resn LYR and elem C")

        # best pose in each orientation class
        q = poses[poses["query"] == query]
        for cls, colour, tag in [("PR/XR", PRXR, "PRXR"), ("NQ", NQ, "NQ")]:
            g = q[q["orientation"] == cls]
            if g.empty:
                print(f"[note] {query}: no pose assigned {cls}")
                continue
            b = g.loc[g["minimizedAffinity"].idxmin()]
            name = f"{query}_{tag}_{b['ligand']}"
            sdf = pose_dir / f"{query}__{b['ligand']}__c{int(b['conformer']):02d}.sdf"
            if _pose(cmd, sdf, int(b["pose"]), name):
                _style_ligand(cmd, name, colour)
                members.append(name)
                print(f"  {query:22s} {cls:5s} {b['ligand']:6s} "
                      f"{b['minimizedAffinity']:7.2f} kcal/mol  rmsd {b['rmsd']:.2f}  -> {name}")
        cmd.group(query, " ".join(members))
        made.append((query, members))
        print(f"  {query}: {arm}, {note}")

    # open on the first one only; a group's own disable does not persist
    for i, (query, members) in enumerate(made):
        if i:
            for m in members:
                cmd.disable(m)
            cmd.disable(query)
    _finish(cmd, out)
    print(f"wrote {out}: {len(made)} double openers, {len(FOLDED)} folded WT refs, "
          "3 crystallographic antennae")


def build_controls(d: Path, out: Path, doubles: Path, n_edge: int) -> None:
    from pymol import cmd

    cmd.reinitialize()
    frame = resources.frame_dir()
    poses = _poses(d)

    _folded(cmd, d, frame, MODEL_RECEPTORS)
    _edges(cmd, doubles, d, frame, n_edge)

    made = []
    for structure, protein, ligand, note in CONTROLS:
        prot = f"{protein}_{structure}"
        pdb = frame / f"{structure}_A_protein.pdb"
        if not pdb.is_file():
            print(f"[skip] {structure}: no {pdb}")
            continue
        cmd.load(pdb, prot)
        cmd.show_as("cartoon", prot)
        cmd.color("grey60", prot)
        cmd.set("cartoon_transparency", 0.6, prot)
        cmd.show("sticks", f"{prot} and resn LYR+RET and not hydro")
        cmd.color("slate", f"{prot} and resn LYR+RET and elem C")
        members = [prot]

        # the carotenoid actually in the density
        xtal = next((p for p in frame.glob(f"{structure}_A_*.sdf")), None)
        if xtal is not None:
            name = f"{protein}_crystal_{xtal.stem.split('_')[-1]}"
            cmd.load(xtal, name)
            _style_ligand(cmd, name, CRYSTAL)
            cmd.set("stick_radius", 0.22, name)
            members.append(name)

        q = poses[poses["structure"] == structure]
        for cls, colour, tag in [("PR/XR", PRXR, "PRXR"), ("NQ", NQ, "NQ")]:
            g = q[q["orientation"] == cls]
            if g.empty:
                print(f"[note] {structure}: no pose assigned {cls}")
                continue
            b = g.loc[g["minimizedAffinity"].idxmin()]
            name = f"{protein}_{tag}_docked"
            sdf = (d / "docking" /
                   f"{protein}__crystal__{structure}__{b['ligand']}__c{int(b['conformer']):02d}.sdf")
            if _pose(cmd, sdf, int(b["pose"]), name):
                _style_ligand(cmd, name, colour)
                members.append(name)
                print(f"  {structure:6s} {cls:5s} {b['ligand']:6s} "
                      f"{b['minimizedAffinity']:7.2f} kcal/mol  rmsd {b['rmsd']:.2f}")
        cmd.group(prot + "_set", " ".join(members))
        made.append((prot + "_set", members))
        print(f"  {structure} ({protein}): {note}")

    for i, (group, members) in enumerate(made):
        if i:
            for m in members:
                cmd.disable(m)
            cmd.disable(group)
    _finish(cmd, out)
    print(f"wrote {out}: {len(made)} crystal controls + {len(FOLDED)} folded WT refs")


def _finish(cmd, out: Path) -> None:
    """A view centred on the fenestration, and the settings that make sticks readable."""
    frame = resources.frame_dir()
    cmd.load(frame / "XR_3DDL_numbering.pdb", "__frame")
    coords = cmd.get_atom_coords("__frame and resi 156 and name CA")
    cmd.delete("__frame")
    cmd.pseudoatom("xr156_CA", pos=coords)
    cmd.hide("everything", "xr156_CA")
    cmd.orient("polymer within 20 of xr156_CA")
    cmd.set("cartoon_side_chain_helper", 1)
    cmd.set("ray_opaque_background", 0)
    cmd.set("stick_h_scale", 1.0)
    cmd.deselect()
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd.save(str(out))


def write_notes(doubles: Path, natives: Path, out: Path, n_edge: int = 3) -> None:
    """A companion table: what each object is, and how far it is from reference geometry.

    `rmsd` is the backbone descriptor distance to the nearest reference antenna of that
    class, and the assignment cutoff is `selection.max_orientation_rmsd` = 3.9 A. The
    natives sit far inside it; the double openers sit near the edge, which is the single
    most important thing to keep in mind while looking at them.
    """
    lines = ["Carotenoid pose sessions -- what to look at",
             "=" * 60, "",
             "Colour: yellow = carotenoid seen in the crystal (ground truth),",
             "        green  = best pose assigned PR/XR,",
             "        orange = best pose assigned NQ,",
             "        slate  = retinal, grey = protein.",
             "",
             "rmsd below is to the nearest reference antenna over the backbone descriptor.",
             "The class assignment cutoff is 3.9 A, so a pose near 3.9 is barely assignable",
             "and its class label carries little weight.", ""]

    def table(title: str, df: pd.DataFrame, key: str, keep: list[str]) -> None:
        a = df[df["orientation"].notna()]
        b = a.loc[a.groupby([key, "orientation"])["minimizedAffinity"].idxmin()]
        b = b[b[key].isin(keep)].sort_values([key, "orientation"])
        lines.append(title)
        lines.append(f"  {'object':24s} {'class':6s} {'ligand':7s} {'affinity':>9s} {'rmsd':>6s}")
        for r in b.to_dict("records"):
            lines.append(f"  {str(r[key]):24.24s} "
                         f"{r['orientation']:6s} {r['ligand']:7s} "
                         f"{r['minimizedAffinity']:9.2f} {r['rmsd']:6.2f}")
        lines.append(f"  -> rmsd median {b['rmsd'].median():.2f}, "
                     f"range {b['rmsd'].min():.2f}-{b['rmsd'].max():.2f}")
        lines.append("")

    dbl = _poses(doubles)
    nat = _poses(natives)
    table("double_opener_poses.pse -- the constructs", dbl, "query",
          [q for q, _, _ in DOUBLES])
    table("positive_control_poses.pse -- crystals", nat, "structure",
          [s for s, _, _, _ in CONTROLS])
    table("folded_WT_refs (in both sessions) -- AF3 models of true binders",
          nat[nat["source"] == "model"], "structure", [st for _, st, _, _, _ in FOLDED])

    # the overlap, which is where the rmsd claim is actually tested
    def ends(df, key, src=None):
        a = df if src is None else df[df["source"] == src]
        a = a[a["orientation"].notna()]
        return a.loc[a.groupby([key, "orientation"])["minimizedAffinity"].idxmin()]
    lo = ends(dbl, "query").nsmallest(n_edge, "rmsd")
    hi = ends(nat, "structure", "model").nlargest(n_edge, "rmsd")
    lines.append("overlap_doubles_lowest_rmsd -- double openers closest to reference geometry")
    lines.append(f"  {'object':24s} {'class':6s} {'ligand':7s} {'affinity':>9s} {'rmsd':>6s}")
    for r in lo.to_dict("records"):
        lines.append(f"  {str(r['query']):24.24s} {r['orientation']:6s} {r['ligand']:7s} "
                     f"{r['minimizedAffinity']:9.2f} {r['rmsd']:6.2f}")
    lines.append("")
    lines.append("overlap_binders_highest_rmsd -- AF3 true binders furthest from it")
    lines.append(f"  {'object':24s} {'class':6s} {'ligand':7s} {'affinity':>9s} {'rmsd':>6s}")
    for r in hi.to_dict("records"):
        lines.append(f"  {str(r['structure']):24.24s} {r['orientation']:6s} {r['ligand']:7s} "
                     f"{r['minimizedAffinity']:9.2f} {r['rmsd']:6.2f}")
    lines.append("")
    lines.append(f"  overlap: doubles reach down to {lo['rmsd'].min():.2f}, "
                 f"true binders reach up to {hi['rmsd'].max():.2f}.")
    lines.append("  NB the high end of the true binders is almost all NQ, their secondary")
    lines.append("  class; every PR/XR assignment among them except HeimdallR1 is under 1.9,")
    lines.append("  and HeimdallR1 is itself one of the descriptor references.")
    lines.append("")

    for q, arm, note in DOUBLES:
        lines.append(f"  {q:24s} {arm:6s} {note}")
    lines.append("")
    for s_, p_, l_, note in CONTROLS:
        lines.append(f"  {s_:6s} {p_:8s} {l_:7s} {note}")
    lines.append("")
    for pr, st, lg, _x, note in FOLDED:
        lines.append(f"  {st:6s} {pr:8s} {lg:7s} {note}")
    lines.append("")
    lines.append("Poses with a cis configuration between the two extreme chain methyls are")
    lines.append("rejected before any of this (selection.min_span_trans = 90 deg), so the")
    lines.append("numbers above are over poses whose interior chain is trans.")
    lines.append("")
    lines.append("Whole-set context (best-scoring assigned pose per structure and class):")
    for lab, d, key in (("crystals", nat[nat["source"] == "crystal"], "structure"),
                        ("AF3 models of true binders", nat[nat["source"] == "model"], "structure"),
                        ("double openers", dbl, "query")):
        a = d[d["orientation"].notna()]
        b = a.loc[a.groupby([key, "orientation"])["minimizedAffinity"].idxmin()]
        lines.append(f"  {lab:26s} n={len(b):3d}  rmsd median {b['rmsd'].median():.2f}  "
                     f"range {b['rmsd'].min():.2f}-{b['rmsd'].max():.2f}  "
                     f"within the native range (<=2.96): {(b['rmsd'] <= 2.96).sum()}/{len(b)}")
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--doubles", type=Path, default=Path("analysis/exp_double_openers"))
    ap.add_argument("--natives", type=Path, default=Path("analysis/exp_rigid_ensemble_v2"))
    ap.add_argument("-o", "--out-dir", type=Path, default=Path("analysis"))
    ap.add_argument("--n-edge", type=int, default=3,
                    help="how many cases to take from each end of the overlap")
    args = ap.parse_args()

    print("=== double openers ===")
    build_doubles(args.doubles, args.out_dir / "double_opener_poses.pse",
                  args.natives, args.n_edge)
    print("\n=== positive controls ===")
    build_controls(args.natives, args.out_dir / "positive_control_poses.pse",
                   args.doubles, args.n_edge)
    print()
    write_notes(args.doubles, args.natives, args.out_dir / "pose_sessions_notes.txt",
                args.n_edge)


if __name__ == "__main__":
    main()
