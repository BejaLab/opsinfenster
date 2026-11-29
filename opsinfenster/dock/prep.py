"""Receptor preparation: one chain, in the XR frame, with or without retinal.

Docking runs in the shared XR-frame box, so the receptor is superposed onto the
frame first (US-align against the repaired 3DDL:A). Everything that is not the
rhodopsin chain goes -- waters, other protomers, lipids, detergents, ions and the
native carotenoid -- except retinal, which is kept or removed on request
(PLAN.md section 5 step 4, and the retinal on/off experiment of section 7):

* free retinal (``RET``) bonded to the chain's lysine: kept, or deleted;
* retinal merged into the lysine (``LYR``, as AlphaFold 3 writes it): kept as is,
  or cut back to the lysine -- LYR's lysine atoms carry the LYS names (N, CA, C,
  O, CB, CG, CD, CE, NZ), so removing retinal means keeping those and renaming.

Hydrogens are stripped: smina types receptor donors itself (checked 2026-11-08:
the score of native zeaxanthin on 8I2Z is identical, -6.686 kcal/mol, for the bare
receptor, with OpenBabel polar hydrogens, and with all hydrogens).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import gemmi

from opsinfenster import align, io

LYS_ATOMS = {"N", "CA", "C", "O", "OXT", "CB", "CG", "CD", "CE", "NZ"}


@dataclass
class Receptor:
    path: Path
    chain: str                  # the chain that was kept
    retinal_in: str | None      # how the input carried retinal: RET, LYR or None
    retinal_kept: bool
    tm_to_frame: float
    rmsd_to_frame: float
    n_removed_hetero: int


def _bonded_ret(model: gemmi.Model, chain: str, st: gemmi.Structure) -> set[tuple[str, int]]:
    """(chain, seqnum) of RET residues within 2 A of a lysine NZ of ``chain``."""
    ns = gemmi.NeighborSearch(model, st.cell, 5).populate()
    keep = set()
    for res in model[chain]:
        if res.name != "LYS":
            continue
        nz = res.find_atom("NZ", "*")
        if nz is None:
            continue
        for mark in ns.find_atoms(nz.pos, "\0", radius=2.0):
            cra = mark.to_cra(model)
            if cra.residue.name in io.RETINAL_NAMES:
                keep.add((cra.chain.name, cra.residue.seqid.num))
    return keep


def strip(st: gemmi.Structure, chain: str, keep_retinal: bool) -> tuple[gemmi.Structure, int]:
    """A copy holding only ``chain`` (and its retinal, if kept); returns it and the
    number of non-polymer residues removed."""
    st = st.clone()
    st.setup_entities()
    st.remove_hydrogens()
    st.remove_alternative_conformations()
    model = st[0]
    while len(st) > 1:
        del st[1]
    ret = _bonded_ret(model, chain, st)
    removed = 0
    ret_residues = []
    for ch in model:
        for i in reversed(range(len(ch))):
            res = ch[i]
            is_ret = (ch.name, res.seqid.num) in ret and res.name in io.RETINAL_NAMES
            if is_ret:
                if keep_retinal:
                    ret_residues.append(res.clone())
                del ch[i]
                continue
            if ch.name != chain or res.entity_type != gemmi.EntityType.Polymer:
                if res.entity_type != gemmi.EntityType.Polymer and res.name not in ("HOH", "WAT"):
                    removed += 1
                del ch[i]
    target = model[chain]
    for res in target:
        # Amino acids that came as HETATM (AlphaFold 3's UNK, MSE) are protein: as
        # ATOM, PyMOL draws them in the snapshots instead of removing them as ligands.
        info = gemmi.find_tabulated_residue(res.name)
        if info is not None and info.is_amino_acid():
            res.het_flag = "A"
        if res.name in io.RETINYL_LYSINE_NAMES and not keep_retinal:
            for j in reversed(range(len(res))):
                if res[j].name not in LYS_ATOMS:
                    del res[j]
            res.name = "LYS"
            res.het_flag = "A"
    for r in ret_residues:  # free retinal goes into the receptor chain, after the polymer
        r.het_flag = "H"
        target.add_residue(r)
    for name in [c.name for c in model if c.name != chain]:
        model.remove_chain(name)
    st.setup_entities()
    return st, removed


def prepare(path: Path, out: Path, frame: gemmi.Structure, usalign_exe: Path | str,
            keep_retinal: bool, chain: str | None = None
            ) -> tuple[Receptor, align.Alignment]:
    """One chain in the XR frame, and the alignment that put it there.

    The alignment comes back because the superposition is also what the checks of
    PLAN.md section 5 are read off -- per-TM completeness, the residue at XR 156, the
    retinal lysine. Running US-align twice for the same structure would be the only
    alternative.
    """
    st = io.read_structure(path)
    chain = io.pick_chain(st, chain)
    retinal_in = io.retinal_state(st, chain)
    stripped, removed = strip(st, chain, keep_retinal)
    aln = align.usalign(stripped, chain, frame, "A", usalign_exe)
    moved = align.superpose(stripped, aln)
    out.parent.mkdir(parents=True, exist_ok=True)
    moved.write_pdb(str(out))
    return Receptor(out, chain, retinal_in, keep_retinal and retinal_in is not None,
                    aln.tm_ref, aln.rmsd, removed), aln
