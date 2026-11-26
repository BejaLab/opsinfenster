#!/usr/bin/env python
"""Energy-minimise structures with one protocol, so models and crystals can be compared.

An experiment for the shape map (PLAN.md section 9, 2026-11-22): the experimental
structures sit off their own AlphaFold 3 models along PC1, by method more than by
antenna. Relaxing both the same way asks how much of that is side-chain packing and
refinement, and how much is the backbone.

Protocols (``--mode``), both amber14 in vacuum (the lining faces lipid, not water),
minimised until the forces fall below ``--tolerance``:

- ``restrained``: every protein heavy atom held at 10 kcal/mol/A2, as AlphaFold's own
  relaxation does. Removes clashes and strain, moves atoms ~0.1-0.3 A.
- ``sidechains``: only the backbone (N, CA, C, O) held, and the Schiff-base lysine
  (bonded to the fixed retinal); other side chains free to settle into the force
  field's packing.

Retinal (RET, or the retinal half of AF3's LYR) and carotenoids have no amber
parameters. They are kept as fixed, uncharged, carbon-like spheres, so side chains
cannot move into their room, and written back unchanged. Lipids, detergents, ions and
water are dropped: an AlphaFold 3 model has none, so keeping them would make the two
kinds of structure differ in more than the protein.

Chain breaks (missing loops) are not built: each piece becomes its own fragment with
free termini. Coordinates are written back onto the input structure, which keeps its
metadata (an entry's `_exptl.method`, a model's pLDDT in B), with hydrogens removed.

Run with the relax prefix (environment-relax.yaml):
    env-relax/bin/python scripts/relax_structures.py --mode restrained -o OUT IN...
Output: OUT/<name>.<mode>.cif per input (<name> as opsinfenster names it: the file
stem, or the directory for AF3's query_model.cif) and OUT/relax_<mode>.tsv.
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import gemmi
import numpy as np
import openmm
from openmm import app, unit
from pdbfixer import PDBFixer

CAROTENOIDS = {"SXN", "22B", "K3I", "A1L4O", "LUT", "BCR", "XAT", "DD6", "LUX"}
RETINAL = {"RET"}
LYS_ATOMS = {"N", "CA", "C", "O", "CB", "CG", "CD", "CE", "NZ", "OXT"}
BACKBONE = {"N", "CA", "C", "O"}
K_RESTRAINT = 10.0 * 4.184 * 100   # 10 kcal/mol/A2 in kJ/mol/nm2
SPHERE = (0.34, 0.36)              # sigma (nm), epsilon (kJ/mol): an sp2/sp3 carbon
AF3_GENERIC = {"query_model", "model"}


def name_of(path: Path) -> str:
    return path.parent.name.removesuffix("_best") if path.stem in AF3_GENERIC else path.stem


def protein_chain(st: gemmi.Structure, chain: str | None) -> str:
    """The chain opsinfenster measures: the named one, or the one with most amino acids
    (as `opsinfenster.io.pick_chain`; 7YTB's longest chain is B)."""
    if chain:
        return chain

    def n_aa(ch):
        return sum(1 for r in ch if (t := gemmi.find_tabulated_residue(r.name)) is not None
                   and t.is_amino_acid() or r.name == "LYR")

    best = max(st[0], key=n_aa)
    if n_aa(best) == 0:
        raise ValueError("no protein chain")
    return best.name


def split(st: gemmi.Structure, chain: str):
    """Protein fragments (split at breaks) as PDB text, and the fixed cofactor atoms.

    Returns (pdb_text, keys, fixed_xyz, lysines): ``keys`` maps each fragment atom,
    in writing order, to (seqnum, icode, atom name) of the input chain; ``fixed_xyz`` the
    retinal/carotenoid heavy atoms (A); ``lysines`` the seqnums whose side chain is
    bonded to retinal (their atoms see no retinal sphere).
    """
    st.remove_hydrogens()
    st.remove_alternative_conformations()
    model = st[0]
    fixed, frags, cur, lysines = [], [], [], set()
    prev_c = None
    for res in model[chain]:
        info = gemmi.find_tabulated_residue(res.name)
        if res.name == "LYR":                     # AF3: lysine + retinal in one residue
            lysines.add(res.seqid.num)
            fixed += [a.pos.tolist() for a in res if a.name not in LYS_ATOMS]
            lys = gemmi.Residue()
            lys.name, lys.seqid, lys.het_flag = "LYS", res.seqid, "A"
            for a in res:
                if a.name in LYS_ATOMS:
                    lys.add_atom(a)
            res = lys
            info = gemmi.find_tabulated_residue("LYS")
        if info is None or not info.is_amino_acid():
            continue
        if res.name == "MSE":
            res.name = "MET"
            for a in res:
                if a.name == "SE":
                    a.name, a.element = "SD", gemmi.Element("S")
        n = res.find_atom("N", "*")
        if prev_c is not None and (n is None or n.pos.dist(prev_c) > 2.0):
            frags.append(cur)
            cur = []
        cur.append(res)
        c = res.find_atom("C", "*")
        prev_c = c.pos if c is not None else None
    frags.append(cur)
    prot = np.array([a.pos.tolist() for f in frags for r in f for a in r])
    for ch in model:                  # cofactors touching this chain, whatever their chain
        for res in ch:
            if res.name in RETINAL | CAROTENOIDS:
                xyz = np.array([a.pos.tolist() for a in res])
                if np.min(np.linalg.norm(xyz[:, None] - prot[None], axis=2)) < 4.5:
                    fixed += xyz.tolist()
    out = gemmi.Structure()
    out.add_model(gemmi.Model(1))
    keys = []
    ids = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
    for i, frag in enumerate(frags):
        ch = gemmi.Chain(ids[i])
        for res in frag:
            r = gemmi.Residue()
            r.name, r.seqid, r.het_flag = res.name, res.seqid, "A"
            for a in res:
                r.add_atom(a)
                keys.append((res.seqid.num, res.seqid.icode, a.name))
            ch.add_residue(r)
        out[0].add_chain(ch)
    out.setup_entities()
    # retinal is bonded to the lysine of the Schiff base: find it in a crystal by contact
    if fixed:
        fx = np.array(fixed)
        for res in model[chain]:
            nz = res.find_atom("NZ", "*")
            if res.name in ("LYS", "LYR") and nz is not None:
                if np.min(np.linalg.norm(fx - np.array(nz.pos.tolist()), axis=1)) < 2.0:
                    lysines.add(res.seqid.num)
    return out.make_pdb_string(), keys, np.array(fixed).reshape(-1, 3), lysines


def relax(path: Path, mode: str, tolerance: float, chain: str | None):
    st = gemmi.read_structure(str(path))
    st.setup_entities()
    chain = protein_chain(st, chain)
    pdb, keys, fixed, lysines = split(st.clone(), chain)
    fixer = PDBFixer(pdbfile=io.StringIO(pdb))
    fixer.findMissingResidues()
    fixer.missingResidues = {}
    fixer.findNonstandardResidues()
    fixer.replaceNonstandardResidues()
    fixer.findMissingAtoms()
    added = sum(len(v) for v in fixer.missingAtoms.values())
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(7.0)
    ff = app.ForceField("amber14-all.xml")
    system = ff.createSystem(fixer.topology, nonbondedMethod=app.NoCutoff, constraints=None)
    top, pos = fixer.topology, fixer.positions
    xyz0 = np.array(pos.value_in_unit(unit.nanometer))

    held = BACKBONE if mode == "sidechains" else None
    rest = openmm.CustomExternalForce("0.5*k*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
    rest.addGlobalParameter("k", K_RESTRAINT)
    for p in ("x0", "y0", "z0"):
        rest.addPerParticleParameter(p)
    for atom in top.atoms():
        schiff = int(atom.residue.id) in lysines and atom.residue.name == "LYS"
        if atom.element is not None and atom.element.symbol != "H" and \
                (held is None or atom.name in held or schiff):
            rest.addParticle(atom.index, xyz0[atom.index].tolist())
    system.addForce(rest)

    nb = next(f for f in system.getForces() if isinstance(f, openmm.NonbondedForce))
    first = system.getNumParticles()
    for _ in fixed:
        system.addParticle(0.0)                    # mass 0: never moves
        nb.addParticle(0.0, *SPHERE)
    near_lys = [a.index for a in top.atoms()
                if int(a.residue.id) in lysines and a.residue.name == "LYS"
                and a.name not in ("N", "CA", "C", "O", "H", "HA")]
    for j in range(first, first + len(fixed)):
        for i in near_lys:
            nb.addException(i, j, 0.0, 1.0, 0.0)
        for k in range(first, j):
            nb.addException(k, j, 0.0, 1.0, 0.0)
    allpos = np.vstack([xyz0, fixed / 10.0]) if len(fixed) else xyz0

    integ = openmm.VerletIntegrator(0.001)
    ctx = openmm.Context(system, integ, openmm.Platform.getPlatformByName("CPU"))
    ctx.setPositions(allpos * unit.nanometer)
    e0 = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    openmm.LocalEnergyMinimizer.minimize(ctx, tolerance, 0)
    state = ctx.getState(getEnergy=True, getPositions=True)
    e1 = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    new = np.array(state.getPositions(asNumpy=True).value_in_unit(unit.nanometer))[:first] * 10

    # back onto the input chain, heavy atoms by (seqnum, icode, name)
    moved = {}
    for atom in top.atoms():
        if atom.element is not None and atom.element.symbol != "H":
            moved[(int(atom.residue.id), atom.residue.insertionCode or " ", atom.name)] = \
                new[atom.index]
    out = gemmi.read_structure(str(path))
    out.setup_entities()
    out.remove_hydrogens()
    out.remove_alternative_conformations()
    shifts, side = [], []
    for res in out[0][chain]:
        for a in res:
            key = (res.seqid.num, res.seqid.icode, "SD" if (res.name == "MSE" and a.name == "SE")
                   else a.name)
            if key in moved and (res.name != "LYR" or a.name in LYS_ATOMS):
                p = moved[key]
                d = float(np.linalg.norm(p - np.array(a.pos.tolist())))
                shifts.append(d)
                if a.name not in BACKBONE:
                    side.append(d)
                a.pos = gemmi.Position(*p)
    unmatched = len(keys) - len(shifts)
    return out, dict(chain=chain, fragments=pdb.count("TER"), fixed_atoms=len(fixed),
                     added_heavy=added, unmatched=unmatched, e0=round(e0, 1), e1=round(e1, 1),
                     rms_shift=round(float(np.sqrt(np.mean(np.square(shifts)))), 3),
                     max_shift=round(float(np.max(shifts)), 3),
                     rms_side=round(float(np.sqrt(np.mean(np.square(side)))), 3))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("inputs", nargs="+", type=Path)
    ap.add_argument("-o", "--out", type=Path, required=True)
    ap.add_argument("--mode", choices=("restrained", "sidechains"), required=True)
    ap.add_argument("--tolerance", type=float, default=10.0, help="kJ/mol/nm (default 10)")
    ap.add_argument("--chain")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in args.inputs:
        name = name_of(p)
        st, info = relax(p, args.mode, args.tolerance, args.chain)
        doc = st.make_mmcif_document()
        doc.write_file(str(args.out / f"{name}.{args.mode}.cif"))
        rows.append({"name": name, "input": str(p), **info})
        print(name, info, flush=True)
    cols = list(rows[0])
    (args.out / f"relax_{args.mode}.tsv").write_text(
        "\t".join(cols) + "\n" + "".join("\t".join(str(r[c]) for c in cols) + "\n" for r in rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
