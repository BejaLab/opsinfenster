"""Pull non-covalent organic ligands out of a structure (port of extract_ref_lig.py).

The prior script used PyMOL: ``organic and not byres (organic and bound_to polymer)``.
This does the same against gemmi -- a ligand residue counts as covalent if any of
its heavy atoms lies within ``covalent_cutoff`` of a polymer heavy atom -- and
writes the result with RDKit, so PyMOL stays out of the non-graphical path.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import gemmi
import numpy as np
from rdkit import Chem

WATERS = {"HOH", "WAT", "DOD", "SOL"}


@dataclass
class Ligand:
    chain: str
    resname: str
    seqnum: int
    names: list[str]
    elements: list[str]
    xyz: np.ndarray  # (n, 3)


def _is_polymer_residue(res: gemmi.Residue) -> bool:
    return res.entity_type == gemmi.EntityType.Polymer


def noncovalent_ligands(st: gemmi.Structure, resnames: set[str] | None = None,
                        covalent_cutoff: float = 2.0) -> list[Ligand]:
    """Organic (carbon-containing), non-water, non-polymer residues not bonded to the polymer."""
    st = st.clone()
    st.setup_entities()
    st.remove_hydrogens()
    st.remove_alternative_conformations()
    model = st[0]
    ns = gemmi.NeighborSearch(model, st.cell, 5).populate()
    out = []
    for ch in model:
        for res in ch:
            if _is_polymer_residue(res) or res.name in WATERS:
                continue
            if resnames is not None and res.name not in resnames:
                continue
            if not any(a.element.name == "C" for a in res):
                continue  # inorganic: ions, sulfate, nitrate ...
            bonded = False
            for atom in res:
                for mark in ns.find_atoms(atom.pos, "\0", radius=covalent_cutoff):
                    cra = mark.to_cra(model)
                    if _is_polymer_residue(cra.residue):
                        bonded = True
                        break
                if bonded:
                    break
            if bonded:
                continue
            out.append(Ligand(ch.name, res.name, res.seqid.num,
                              [a.name for a in res], [a.element.name for a in res],
                              np.array([[a.pos.x, a.pos.y, a.pos.z] for a in res])))
    return out


def ligand_to_mol(lig: Ligand) -> Chem.Mol:
    """RDKit molecule with bonds perceived from distances (heavy atoms only)."""
    lines = []
    for i, (name, el, (x, y, z)) in enumerate(zip(lig.names, lig.elements, lig.xyz), 1):
        lines.append(f"HETATM{i:5d} {name:<4s} {lig.resname:>3.3s} {lig.chain[:1] or 'A'}"
                     f"{lig.seqnum % 10000:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00"
                     f"          {el:>2s}")
    mol = Chem.MolFromPDBBlock("\n".join(lines) + "\nEND\n", sanitize=False,
                               removeHs=False, proximityBonding=True)
    if mol is None:
        raise ValueError(f"RDKit could not read ligand {lig.resname} {lig.chain}{lig.seqnum}")
    mol.SetProp("_Name", f"{lig.resname}_{lig.chain}{lig.seqnum}")
    return mol


def write_sdf(ligands: list[Ligand], path: Path) -> None:
    if not ligands:
        raise ValueError(f"no ligands to write to {path}")
    with Chem.SDWriter(str(path)) as w:
        for lig in ligands:
            w.write(ligand_to_mol(lig))
