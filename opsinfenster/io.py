"""Reading structures, picking the rhodopsin chain, detecting retinal.

The full cleanup (solvent, altlocs, ligand whitelist, LYR -> LYS + RET split)
is ``cleanup.py`` in milestone 3; this module holds only what the ported
prior-work steps need now.
"""

from __future__ import annotations

from pathlib import Path

import gemmi

RETINAL_NAMES = {"RET"}           # free retinal (Schiff base drawn as a separate residue)
RETINYL_LYSINE_NAMES = {"LYR"}    # retinal covalently merged into the lysine


def read_structure(path: str | Path) -> gemmi.Structure:
    st = gemmi.read_structure(str(path))
    st.setup_entities()
    if len(st) == 0:
        raise ValueError(f"{path}: no models")
    return st


def _n_amino_acids(chain: gemmi.Chain) -> int:
    n = 0
    for res in chain:
        info = gemmi.find_tabulated_residue(res.name)
        if (info is not None and info.is_amino_acid()) or res.name in RETINYL_LYSINE_NAMES:
            n += 1
    return n


def pick_chain(st: gemmi.Structure, chain: str | None = None) -> str:
    """The named chain, or the first chain with the most amino-acid residues."""
    model = st[0]
    names = [ch.name for ch in model]
    if chain is not None:
        if chain not in names:
            raise ValueError(f"chain {chain!r} not found (have {', '.join(names)})")
        return chain
    best = max(model, key=_n_amino_acids, default=None)
    if best is None or _n_amino_acids(best) == 0:
        raise ValueError("no protein chain found")
    return best.name


def retinal_state(st: gemmi.Structure, chain: str) -> str | None:
    """'RET', 'LYR' or None: how retinal is present in ``chain``.

    RET is looked for in the chain itself and, failing that, within 2.0 A of the
    chain's lysine NZ atoms -- some files put ligands in a chain of their own.
    """
    model = st[0]
    ch = model[chain]
    names = {res.name for res in ch}
    if names & RETINYL_LYSINE_NAMES:
        return "LYR"
    if names & RETINAL_NAMES:
        return "RET"
    ns = gemmi.NeighborSearch(model, st.cell, 5).populate()
    for res in ch:
        if res.name != "LYS":
            continue
        nz = res.find_atom("NZ", "*")
        if nz is None:
            continue
        for mark in ns.find_atoms(nz.pos, "\0", radius=2.0):
            cra = mark.to_cra(model)
            if cra.residue.name in RETINAL_NAMES:
                return "RET"
    return None


def looks_predicted(st: gemmi.Structure, chain: str) -> bool:
    """True when the B-factor column looks like pLDDT (all CA values in 0-100, mean > 40,
    and not a single constant). A heuristic for the provenance column, not a proof."""
    vals = [res.find_atom("CA", "*").b_iso for res in st[0][chain]
            if res.find_atom("CA", "*") is not None]
    if len(vals) < 10:
        return False
    lo, hi = min(vals), max(vals)
    return 0.0 <= lo and hi <= 100.0 and hi > lo and sum(vals) / len(vals) > 40.0
