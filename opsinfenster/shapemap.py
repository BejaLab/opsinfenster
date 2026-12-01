"""Labels and a picture for the fenestration shape map.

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

from opsinfenster import resources, section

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


MAP_DIR = "shape_map"


@dataclass(frozen=True)
class Base:
    """A bundled shape map: the fit, the references it was fitted on, and their outlines.

    A PCA fitted once and only projected thereafter, so that two users get the same
    picture of the same references. ``af3`` is fitted on the
    natural wild-type AlphaFold 3 models, ``all`` on those plus the experimental entries;
    which to read a query against depends on what the query is, since a structure and
    its own model sit measurably apart on PC1 (2026-11-22).
    """

    name: str
    ordination: section.Ordination
    references: pd.DataFrame            # one row per reference, with its scores and labels
    configurations: dict[str, np.ndarray]   # slid landmarks, (k, 2), for shape distances
    built: str
    parameters: dict                    # the `section` config the map was built with

    def project(self, outlines: dict[str, np.ndarray]) -> pd.DataFrame:
        """Scores of new outlines on this map, one row per outline."""
        pcs = [f"PC{i + 1}" for i in range(len(self.ordination.components))]
        rows = [dict(zip(pcs, self.ordination.project(o).round(4))) | {"query": n}
                for n, o in outlines.items()]
        return pd.DataFrame(rows, columns=["query", *pcs])

    def nearest(self, outlines: dict[str, np.ndarray], n: int = 5) -> pd.DataFrame:
        """Each outline's nearest references, by RMS distance between slid landmarks (A).

        The answer to "what is mine like", and a shape distance rather than a distance
        in the plane of two principal components -- two structures can sit close on
        PC1-PC2 and differ on an axis the map does not draw.
        """
        names = list(self.configurations)
        if not names:
            return pd.DataFrame(columns=["query", "rank", "reference", "rms_distance"])
        ref = np.array([self.configurations[r] for r in names])
        k = self.ordination.k
        rows = []
        for q, o in outlines.items():
            c = section.slide(o, self.ordination.consensus, k)
            d = np.sqrt(((ref - c) ** 2).sum(axis=-1).mean(axis=-1))
            for rank, j in enumerate(np.argsort(d)[:n], 1):
                rows.append({"query": q, "rank": rank, "reference": names[j],
                             "rms_distance": round(float(d[j]), 3)})
        return pd.DataFrame(rows)


def bases() -> list[str]:
    """The bundled maps, by name."""
    try:
        d = resources.data_path(MAP_DIR)
    except resources.DataNotFound:
        return []
    return sorted(p.stem for p in d.glob("*.json"))


def load_base(name: str, section_cfg: dict | None = None) -> Base:
    """Read a bundled map, refusing one built under other section parameters.

    The outline of a query measured with another probe, grid or exit cut is not the same
    measurement, so projecting it into this space would put a number on a comparison
    that was never made. The map records what it was built with and this refuses the
    mismatch, naming the parameters that differ.
    """
    import json

    path = resources.data_path(MAP_DIR, f"{name}.json")
    d = json.loads(path.read_text())
    if section_cfg is not None:
        differ = {k: (v, section_cfg.get(k)) for k, v in d["section"].items()
                  if k in section_cfg and section_cfg[k] != v}
        if differ:
            raise ValueError(
                f"the bundled map '{name}' was built with other section parameters, so a "
                "query measured with these is not comparable: "
                + "; ".join(f"{k} {was!r} then, {now!r} now" for k, (was, now) in differ.items()))
    o = section.Ordination(np.asarray(d["consensus"], dtype=float),
                           np.asarray(d["mean"], dtype=float),
                           np.asarray(d["components"], dtype=float),
                           np.asarray(d["explained"], dtype=float))
    refs = pd.read_csv(resources.data_path(MAP_DIR, f"{name}.tsv"), sep="\t")
    configs = {k: np.asarray(v, dtype=float) for k, v in d.get("configurations", {}).items()}
    return Base(name, o, refs, configs, d.get("built", "?"), d["section"])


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

    Columns kept: name, chain, family, binder, role, and carotenoid -- the one bound in
    that entry, and **NaN** (not None: pandas converts it) when the entry is apo, so
    test it with ``pandas.isna`` rather than ``is None``.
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


def _annotator(ax):
    """Label points without stacking the text: step a label down until it is clear.

    Collisions are judged in **display** coordinates, not data ones: the maps differ in
    scale -- the bundled bases span 25 PC1 units where a map fitted on queries spans 5 --
    and a threshold in data units that separates labels on one buries them on the other.
    """
    placed: list[tuple[float, float, float]] = []

    def free(px: float, py: float, dy: float) -> bool:
        return not any(abs(px - qx) < 75 and abs((py + dy) - (qy + qdy)) < 11
                       for qx, qy, qdy in placed)

    def put(x: float, y: float, text: str, **kw):
        px, py = ax.transData.transform((x, y))
        box = ax.get_window_extent()
        # Offsets away from the point, alternating below and above and growing, so a
        # dense corner spreads both ways instead of marching off the bottom axis.
        dy = next((d for i in range(16) for d in (-10.0 - 11 * i, 12.0 + 11 * i)
                   if box.y0 + 5 <= py + d <= box.y1 - 5 and free(px, py, d)), -10.0)
        placed.append((px, py, dy))
        ax.annotate(text, (x, y), xytext=(7, dy), textcoords="offset points", **kw)

    return put


def _turned(outside: str):
    """How outlines are drawn for ``snapshot.outside``: the points, the limits, a note.

    ``down`` is the frame's own view (x right, y up towards the cytoplasm). ``up`` is
    the same picture turned half a turn about the origin: both axes negated, the
    limits with them, a rotation like the snapshots' and not a mirror image.
    """
    if outside not in ("up", "down"):
        raise ValueError("outside must be 'up' or 'down'")
    k = 1.0 if outside == "down" else -1.0
    xlim, ylim = sorted((-5 * k, 3 * k)), sorted((-4.5 * k, 6 * k))
    note = ("y up along TM5 to CA160, outside down" if k > 0
            else "y down along TM5 to CA160, outside up")
    return (lambda xy: np.asarray(xy) * k), tuple(xlim), tuple(ylim), note


def draw(scores: pd.DataFrame, labels: pd.DataFrame, ordination, path: Path,
         title: str = "", outside: str = "down") -> None:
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

    ``outside`` (``snapshot.outside``) turns the outlines of the two insets half a turn
    when ``up``; the scatter is untouched.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.spatial import ConvexHull

    # Match on `fitted` as well when the labels carry it: a query may be named after a
    # reference -- it may *be* that protein's model -- and then the name alone matches
    # two different points.
    keys = ["query", "fitted"] if "fitted" in labels else ["query"]
    d = scores.merge(labels.drop(columns=[c for c in scores if c not in keys],
                                 errors="ignore"), on=keys, how="left")
    d["binder"] = d["binder"].fillna(False).astype(bool)
    d["colour"] = d["family"].map(FAMILY_COLOURS).fillna(OTHER_COLOUR)
    d["marker"] = d["at_160"].map(RESIDUE_MARKERS).fillna(OTHER_MARKER)
    d["label"] = d["label"].fillna(d["query"]) if "label" in d else d["query"]
    d["bound"] = d.get("bound")
    d["predicted"] = d["predicted"].fillna(False).astype(bool) if "predicted" in d else False
    fit, proj = d[d.fitted], d[~d.fitted]

    fig = plt.figure(figsize=(17, 9))
    a = fig.add_axes([0.05, 0.17, 0.55, 0.75])
    a.axhline(0, color="0.88", lw=.6, zorder=0)
    a.axvline(0, color="0.88", lw=.6, zorder=0)
    for (colour, marker, binder), g in fit.groupby(["colour", "marker", "binder"]):
        a.scatter(g.PC1, g.PC2, marker=marker, s=70 if binder else 34,
                  facecolor=colour if binder else "none", edgecolor="k" if binder else colour,
                  lw=.8 if binder else 1.2, zorder=4 if binder else 3)
    a.autoscale_view()
    label_at = _annotator(a)
    for _, r in fit[fit.binder].sort_values("PC2", ascending=False).iterrows():
        label_at(r.PC1, r.PC2, r["query"], fontsize=8, weight="bold", zorder=6)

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
        label_at(r.PC1, r.PC2, text, fontsize=7.5, style="italic", zorder=6)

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
    a.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=4,
             frameon=False)
    o = ordination
    a.set_xlabel(f"PC1 ({o.explained[0]:.0%})")
    a.set_ylabel(f"PC2 ({o.explained[1]:.0%})")
    a.set_title(title, fontsize=9)

    turn, xlim, ylim, note = _turned(outside)
    for k in range(2):
        b = fig.add_axes([0.65, 0.53 - 0.46 * k, 0.32, 0.40])
        sd = fit[f"PC{k + 1}"].std()
        for s, c, lab in ((-2, "tab:blue", "-2 SD"), (0, "k", "mean"), (2, "tab:red", "+2 SD")):
            ring = turn((o.mean + s * sd * o.components[k]).reshape(-1, 2))
            b.plot(*np.vstack([ring, ring[:1]]).T, color=c, lw=1.6 if s == 0 else 1.1, label=lab)
        b.plot(0, 0, "k+")
        b.set_aspect("equal")
        b.set_xlim(*xlim)
        b.set_ylim(*ylim)
        b.legend(fontsize=7, loc="lower right" if outside == "down" else "upper left")
        b.set_title(f"PC{k + 1}: outline at -2 / +2 SD (A; {note})", fontsize=8)
    fig.savefig(path, dpi=90)
    plt.close(fig)


def draw_outlines(outlines: dict[str, np.ndarray], sections: pd.DataFrame, path: Path,
                  title: str = "", columns: int = 6, outside: str = "down") -> None:
    """One panel per structure: its cross-section outline in its own CA frame.

    The picture of what `check` measures for any rhodopsin, beside the two PyMOL views.
    All panels share one scale, so the outlines compare by eye; the axes are the frame's
    (x right, y up along TM5 from CA156 to CA160) and the origin is the CA centroid.
    Structures with no closed outline are listed in the caption rather than drawn: an
    empty panel would read as a measurement, and it is the absence of one.
    ``outside`` (``snapshot.outside``) turns every panel half a turn when ``up``.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    turn, xlim, ylim, _ = _turned(outside)
    area = sections.set_index("query")["area"].to_dict() if len(sections) else {}
    names = list(outlines)
    n = max(len(names), 1)
    cols = min(columns, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(2.3 * cols, 2.5 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.set_axis_off()
    for ax, name in zip(axes.ravel(), names):
        o = turn(outlines[name])
        ax.set_axis_on()
        ax.axhline(0, color="0.9", lw=.6)
        ax.axvline(0, color="0.9", lw=.6)
        ax.fill(*np.vstack([o, o[:1]]).T, facecolor="#2a7ab9", alpha=.18, lw=0)
        ax.plot(*np.vstack([o, o[:1]]).T, color="#2a7ab9", lw=1.4)
        ax.set_aspect("equal")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.tick_params(labelsize=6)
        a = area.get(name)
        ax.set_title(f"{name}\n{a:.1f} A2" if a is not None else name, fontsize=7.5)
    missing = [str(q) for q in sections.get("query", []) if q not in outlines]
    caption = title
    if missing:
        caption += ("\n" if caption else "") + "no closed outline: " + ", ".join(missing)
    if caption:
        fig.suptitle(caption, fontsize=8, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97 if caption else 1))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def label_structures(queries, sections: pd.DataFrame, diamond: Path | None,
                     log=print) -> pd.DataFrame:
    """Add to ``sections`` what each structure is, so the map can be read.

    ``label`` (the curated name when the file is named by a PDB accession in the
    reference table), ``bound`` (the carotenoid the structure itself carries, read from
    the coordinates so a structure from outside the table is read the same way),
    ``predicted`` (a model rather than an experimental entry), and -- when DIAMOND is
    there -- the nearest bundled reference, its family, and whether the structure is one
    of the bundled binders.

    The family here is a proxy: the family of the nearest **bundled reference sequence**,
    not a classification. ``checks.tsv`` carries the atlas family from the clade call,
    which is the better answer; this one exists so that the map's colours and the
    bundled references' colours mean the same thing.
    """
    from opsinfenster import io

    t = sections.copy()
    table = reference_structures()
    pdb = t["query"].str.split(".").str[0].str.upper()        # 3DDL.relaxed -> 3DDL
    t["label"] = [f"{table.loc[p, 'name']} {q}" if p in table.index else None
                  for p, q in zip(pdb, t["query"])]
    codes = carotenoid_codes()
    by_name = {q.name: q for q in queries}
    given = {n: io.read_structure(by_name[n].path) for n in t["query"] if n in by_name}
    t["bound"] = [bound_carotenoid(given[n], codes) if n in given else None
                  for n in t["query"]]
    t["predicted"] = [is_model(given[n], by_name[n].receptor.chain) if n in given else False
                      for n in t["query"]]
    if diamond is None:
        log("no reference labels: DIAMOND was not found")
        return t
    from opsinfenster.dock import pipeline

    seqs = pipeline.sequences([by_name[n] for n in t["query"] if n in by_name])
    return t.merge(nearest_references(seqs, diamond), on="query", how="left")
