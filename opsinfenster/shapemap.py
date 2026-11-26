"""Labels and a picture for the fenestration shape map (PLAN.md section 9).

The map itself is `section.shape_map`. This module says what each point is, so the
scatter can be read: the family of its nearest bundled reference (DIAMOND), whether it
is one of the bundled antenna binders, and the residue at XR 160. It then draws the map.

The family of a query is the family of the nearest bundled reference sequence, a proxy
and not a classification. A structure counts as a given bundled protein, and so as a
binder if that protein binds, only when it is at least ``SAME_PROTEIN`` identical to
it: the AlphaFold 3 model of a binder and its experimental structures land there.

An experimental structure is named from the curated reference table
(`data/reference_structures.tsv`) when its file is named by its PDB accession. Whether a
carotenoid is bound is read off the structure itself, by the carotenoid CCD codes of the
PDB survey (`data/pdb_candidates.tsv`), so that a structure from outside the table is
read the same way. A carotenoid-bound
structure belongs on the map only as a projected point, marked as such: the antenna
holds room no query model has.
"""

from __future__ import annotations

import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import gemmi
import numpy as np
import pandas as pd

from opsinfenster import resources

SAME_PROTEIN = 95.0                # % identity, over at least SAME_COVER of the query
SAME_COVER = 80.0
# Bundled sequences: (file, which records are binders). Substitution variants (the
# closed/opened calibration records) are left out: they are not proteins of their own.
SOURCES = (("antenna_binders.fasta", "all"), ("references.fasta", "role"),
           ("nonfenestrated_wt.fasta", "none"))
BINDER_ROLES = {"frame", "orientation-ref", "positive"}
VARIANT_ROLES = {"CLOSED", "OPENED"}

FAMILY_COLOURS = {"XR": "#e08a1e", "PR": "#2a7ab9", "NQ": "#3a9a4a", "HeimdallRs": "#c03a8a"}
OTHER_COLOUR = "0.55"
RESIDUE_MARKERS = {"T": "o", "G": "s", "A": "^", "S": "D", "M": "v"}
OTHER_MARKER = "P"


@dataclass(frozen=True)
class Reference:
    name: str
    family: str
    binder: bool
    sequence: str


def _fasta(path: Path) -> list[tuple[str, str]]:
    records, head, seq = [], None, []
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            if head is not None:
                records.append((head, "".join(seq)))
            head, seq = line[1:].strip(), []
        elif line.strip():
            seq.append(line.strip())
    if head is not None:
        records.append((head, "".join(seq)))
    return records


def bundled_references() -> dict[str, Reference]:
    """The wild-type sequences shipped in `data/af3/`, with family and binder status.

    The family is the header's second word (the Rhodopsin Atlas family); a record of
    `references.fasta` is a binder when its role is frame, orientation-ref or positive.
    """
    refs = {}
    for fname, rule in SOURCES:
        for head, seq in _fasta(resources.data_path("af3", fname)):
            fields = [f.strip() for f in head.split("|")]
            name, family = fields[0].split()[:2]
            role = fields[-1].split()[0] if fields[-1] else ""
            if role in VARIANT_ROLES:
                continue
            binder = rule == "all" or (rule == "role" and role in BINDER_ROLES)
            refs.setdefault(name, Reference(name, family, binder, seq))
    return refs


def carotenoid_codes() -> dict[str, str]:
    """CCD code -> carotenoid name, every carotenoid the PDB survey found bound."""
    t = pd.read_csv(resources.data_path("pdb_candidates.tsv"), sep="\t", dtype=str)
    t = t.dropna(subset=["carotenoid_ccd"])
    return dict(zip(t.carotenoid_ccd.str.strip(), t.carotenoid.str.strip()))


def bound_carotenoid(st: gemmi.Structure, codes: dict[str, str]) -> str | None:
    """The carotenoid(s) present in the structure's first model, by CCD code, or None."""
    found = sorted({codes[r.name] for ch in st[0] for r in ch if r.name in codes})
    return ", ".join(found) or None


def is_model(st: gemmi.Structure, chain: str) -> bool:
    """A prediction rather than an experimental structure.

    An entry from the PDB states its method (`_exptl.method`); an AlphaFold 3 model
    states none. Only without that record does the pLDDT-like B-factor heuristic of
    `io.looks_predicted` decide, which on its own calls 3DDL a model.
    """
    from opsinfenster import io

    return not st.meta.experiments and io.looks_predicted(st, chain)


def reference_structures() -> pd.DataFrame:
    """The curated reference table, indexed by PDB accession (entries from a PDB only).

    Columns kept: name, chain, family, binder, role, and carotenoid (bound in that
    entry, missing when apo).
    """
    t = pd.read_csv(resources.data_path("reference_structures.tsv"), sep="\t", comment="#",
                    dtype=str)
    t = t[t.source.str.startswith("PDB:")].copy()
    t["pdb"] = t.source.str.removeprefix("PDB:").str.upper()
    t["carotenoid"] = [None if c.strip() == "-" else c.strip() for c in t.carotenoid]
    return t.set_index("pdb")[["name", "chain", "family", "binder", "role", "carotenoid"]]


def nearest_references(sequences: dict[str, str], diamond: Path,
                       refs: dict[str, Reference] | None = None) -> pd.DataFrame:
    """Per sequence: its nearest bundled reference by DIAMOND, and what that makes it.

    Columns: query, reference, family, pident, protein (the reference when it is the
    same protein, else empty) and binder (the same protein as a bundled binder).
    """
    refs = refs if refs is not None else bundled_references()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "refs.faa").write_text("".join(f">{r.name}\n{r.sequence}\n" for r in refs.values()))
        (tmp / "q.faa").write_text("".join(f">{n}\n{s}\n" for n, s in sequences.items()))
        subprocess.run([str(diamond), "makedb", "--in", str(tmp / "refs.faa"),
                        "--db", str(tmp / "refs"), "--quiet"], check=True)
        subprocess.run([str(diamond), "blastp", "--ultra-sensitive", "-k", "1", "--quiet",
                        "-q", str(tmp / "q.faa"), "-d", str(tmp / "refs"),
                        "-o", str(tmp / "hits.tsv"),
                        "--outfmt", "6", "qseqid", "sseqid", "pident", "qcovhsp"], check=True)
        hits = pd.read_csv(tmp / "hits.tsv", sep="\t", header=None,
                           names=["query", "reference", "pident", "qcov"],
                           dtype={"query": str, "reference": str})
    hits = hits.drop_duplicates("query").set_index("query")
    rows = []
    for name in sequences:
        if name not in hits.index:
            rows.append({"query": name, "reference": None, "family": None, "pident": None,
                         "protein": None, "binder": False})
            continue
        h = hits.loc[name]
        ref = refs[h.reference]
        same = h.pident >= SAME_PROTEIN and h.qcov >= SAME_COVER
        rows.append({"query": name, "reference": ref.name, "family": ref.family,
                     "pident": round(float(h.pident), 1), "protein": ref.name if same else None,
                     "binder": bool(same and ref.binder)})
    return pd.DataFrame(rows)


def draw(scores: pd.DataFrame, labels: pd.DataFrame, ordination, path: Path,
         title: str = "") -> None:
    """The PC1-PC2 scatter, and the outline at -2 / mean / +2 SD along each axis.

    ``scores`` is `section.shape_map`'s table; ``labels`` has, per query, ``family``,
    ``binder``, ``protein`` and ``at_160`` (missing ones are drawn grey and plain), and
    optionally ``label`` (the name shown), ``bound`` (the carotenoid in the structure)
    and ``predicted`` (a model, not an experimental structure).

    Fitted structures: colour by family, marker by the residue at XR 160, binders filled
    and named, the rest hollow. Projected structures: a protein with three or more of
    predicted (an AlphaFold 3 ensemble) is drawn as dots and their hull; otherwise each
    is a star, named, with a dashed line to the fitted structure of the same protein:
    filled when apo, white with a coloured edge when a carotenoid is bound.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.spatial import ConvexHull

    d = scores.merge(labels.drop(columns=[c for c in scores if c != "query"], errors="ignore"),
                     on="query", how="left")
    d["binder"] = d["binder"].fillna(False).astype(bool)
    d["colour"] = d["family"].map(FAMILY_COLOURS).fillna(OTHER_COLOUR)
    d["marker"] = d["at_160"].map(RESIDUE_MARKERS).fillna(OTHER_MARKER)
    d["label"] = d["label"].fillna(d["query"]) if "label" in d else d["query"]
    d["bound"] = d.get("bound")
    d["predicted"] = d["predicted"].fillna(False).astype(bool) if "predicted" in d else False
    fit, proj = d[d.fitted], d[~d.fitted]

    fig = plt.figure(figsize=(17, 9))
    a = fig.add_axes([0.05, 0.08, 0.55, 0.84])
    a.axhline(0, color="0.88", lw=.6, zorder=0)
    a.axvline(0, color="0.88", lw=.6, zorder=0)
    for (colour, marker, binder), g in fit.groupby(["colour", "marker", "binder"]):
        a.scatter(g.PC1, g.PC2, marker=marker, s=70 if binder else 34,
                  facecolor=colour if binder else "none", edgecolor="k" if binder else colour,
                  lw=.8 if binder else 1.2, zorder=4 if binder else 3)
    for _, r in fit[fit.binder].iterrows():
        a.annotate(r["query"], (r.PC1, r.PC2), fontsize=8, weight="bold", xytext=(6, 4),
                   textcoords="offset points", zorder=6)

    models = proj[proj.predicted]
    clouds = [g for _, g in models.groupby(models["protein"].fillna(models["query"]))
              if len(g) >= 3]
    singles = proj[~proj["query"].isin([q for g in clouds for q in g["query"]])]
    for g in clouds:
        c = g.colour.iloc[0]
        pts = g[["PC1", "PC2"]].to_numpy()
        a.scatter(*pts.T, s=6, color=c, alpha=.35, lw=0, zorder=1)
        hull = pts[ConvexHull(pts).vertices]
        a.fill(*hull.T, facecolor=c, alpha=.07, edgecolor="none", zorder=1)
        a.plot(*np.vstack([hull, hull[:1]]).T, color=c, lw=1.0, alpha=.8, zorder=2)
    anchor = {r.protein: (r.PC1, r.PC2) for r in fit.itertuples() if isinstance(r.protein, str)}
    placed = []
    for _, r in singles.sort_values("PC2", ascending=False).iterrows():
        if r["protein"] in anchor:
            x0, y0 = anchor[r["protein"]]
            a.plot([x0, r.PC1], [y0, r.PC2], ls="--", lw=1.0, color=r.colour, zorder=3)
        if isinstance(r.bound, str):
            a.scatter(r.PC1, r.PC2, marker="*", s=300, facecolor="white", edgecolor=r.colour,
                      lw=1.6, zorder=5)
        else:
            a.scatter(r.PC1, r.PC2, marker="*", s=260, facecolor=r.colour, edgecolor="k",
                      lw=.8, zorder=5)
        text = r.label + (f" + {r.bound}" if isinstance(r.bound, str) else "")
        dy = -10                     # step a label down while it would sit on another
        while any(abs(r.PC1 - x) < 1.2 and abs(r.PC2 - y) < 0.12 and abs(dy - e) < 9
                  for x, y, e in placed):
            dy -= 9
        placed.append((r.PC1, r.PC2, dy))
        a.annotate(text, (r.PC1, r.PC2), fontsize=7.5, style="italic", xytext=(7, dy),
                   textcoords="offset points", zorder=6)

    for f, c in FAMILY_COLOURS.items():
        if f in set(d.family):
            a.scatter([], [], marker="s", s=60, color=c, label=f"family {f}")
    for x, m in RESIDUE_MARKERS.items():
        if x in set(fit.at_160):
            a.scatter([], [], marker=m, s=40, facecolor="none", edgecolor="k",
                      label=f"{x} at XR 160")
    a.scatter([], [], marker="o", s=60, facecolor="0.6", edgecolor="k", label="binders")
    is_bound = singles.bound.map(lambda b: isinstance(b, str))
    if (~is_bound).any():
        a.scatter([], [], marker="*", s=180, facecolor="0.6", edgecolor="k",
                  label="projected (not fitted), linked to its fitted protein")
    if is_bound.any():
        a.scatter([], [], marker="*", s=200, facecolor="white", edgecolor="0.4", lw=1.6,
                  label="projected, carotenoid bound")
    if clouds:
        a.scatter([], [], s=12, color="0.5", alpha=.5, label="projected ensembles and their hull")
    a.legend(fontsize=8, loc="lower left")
    o = ordination
    a.set_xlabel(f"PC1 ({o.explained[0]:.0%})")
    a.set_ylabel(f"PC2 ({o.explained[1]:.0%})")
    a.set_title(title, fontsize=9)

    for k in range(2):
        b = fig.add_axes([0.65, 0.53 - 0.46 * k, 0.32, 0.40])
        sd = fit[f"PC{k + 1}"].std()
        for s, c, lab in ((-2, "tab:blue", "-2 SD"), (0, "k", "mean"), (2, "tab:red", "+2 SD")):
            ring = (o.mean + s * sd * o.components[k]).reshape(-1, 2)
            b.plot(*np.vstack([ring, ring[:1]]).T, color=c, lw=1.6 if s == 0 else 1.1, label=lab)
        b.plot(0, 0, "k+")
        b.set_aspect("equal")
        b.set_xlim(-5, 3)
        b.set_ylim(-4.5, 6)
        b.legend(fontsize=7, loc="lower right")
        b.set_title(f"PC{k + 1}: outline at -2 / +2 SD (A; x right, y up along TM5 to CA160)",
                    fontsize=8)
    fig.savefig(path, dpi=90)
    plt.close(fig)
