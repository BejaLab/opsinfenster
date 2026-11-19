"""Choosing poses and calling the orientation (port of filter_ligands.py).

Two things live here:

* ``assign_orientations`` -- the PLAN.md section 6 call: a pose belongs to an
  orientation class if its whole-backbone RMSD to *any* reference of that class
  is at or below the cutoff. (Whole backbone, not the prior work's core atoms:
  see ``poses``.)
* ``winner`` -- the section 6 call: the best ``minimizedAffinity`` among the
  poses that fit an orientation, ties broken on that RMSD. This works **only if
  the ligand was docked with its conjugated chain rigid** (see ``PLAN.md`` section
  6 and ``scripts/exp_rigid_ensemble.py``). Measured 2026-11-09 on the native
  protein-antenna pairs: with every torsion free, smina twists the polyene (37 % of
  main-chain torsions beyond 30 deg against 6 % in the real complexes) and this rule
  picks the right class 3/14; with the chain in the rigid PDBQT ROOT and an ensemble
  for the chain's own conformers, the same rule picks it 10/12. An occupancy-based
  alternative drafted the same day was withdrawn: it also scores 10/12 and agrees
  with this rule on every pair.
* ``class_report`` / ``call_summary`` -- what the workflow reports for a query:
  every orientation class that is *reachable* at all (some pose matches one of its
  references within the cutoff), each with its best-scoring pose, and the gap between
  them. A class absent from the report was never reached; a class present but behind
  by less than ``min_margin`` is not beaten, only outscored.
* ``winner`` -- the single best assigned pose. Kept because the native-pair
  experiments are scored with it, but it is not what the workflow reports: it
  collapses the two facts above into one label and hides how close the runner-up was.
* ``prior_tiers`` -- the prior work's two-tier filter, kept verbatim in logic so
  its results can be reproduced while calibration (section 7) replaces it:
  per ligand, poses within ``max_core_rmsd`` sorted by affinity then RMSD; if
  none, poses within ``max_anchor_dist`` of the anchor sorted by that distance
  then affinity; otherwise the ligand is dropped.

Fixed in the port: the prior script used ``groupby('Ligand').apply(...)``, which
under pandas >= 3 no longer passes the grouping column to the function, so the
``Ligand`` column vanished from its output. The tiers are written as a plain
loop here.
"""

from __future__ import annotations

import pandas as pd

AFFINITY = "minimizedAffinity"


METRIC = "backbone_rmsd"


def best_per_pose(scores: pd.DataFrame, metric: str = METRIC) -> pd.DataFrame:
    """For each (ligand, pose, class): the nearest reference of that class."""
    idx = scores.groupby(["ligand", "pose", "orientation_class"])[metric].idxmin()
    return scores.loc[idx].reset_index(drop=True)


# Smallest |torsion| a pose may have anywhere between the two extreme chain methyls and
# still be scored, in degrees from cis (180 is trans). A conjugated chain does not adopt
# a cis configuration in its interior, and a pose that does is an artefact of the
# conformer generator rather than a binding mode: the chain is rigid during docking, so
# a twisted interior torsion comes in with the conformer and every pose from it inherits
# the same break. 90 is the plain reading -- nothing on the cis side of perpendicular.
# Measured on the nine reference carotenoids (2026-11-16) the interior torsions sit at
# 157.0-178.3 deg, so this could be tightened as far as ~150 before it starts rejecting
# real antenna geometry. The one reference it does reject is 9JOU's zeaxanthin, whose
# deposited coordinates carry two torsions at exactly 0.0 deg and no bond orders at all.
MIN_SPAN_TRANS = 90.0


def assign_orientations(scores: pd.DataFrame, max_rmsd: float,
                        metric: str = METRIC,
                        min_span_trans: float | None = None) -> pd.DataFrame:
    """One row per pose: its assigned class (or None), nearest reference and RMSD.

    A pose whose interior chain geometry fails ``min_span_trans`` is left unassigned,
    the same way one that matches no reference within ``max_rmsd`` is: the row stays,
    carrying the measurement that rejected it, and ``class_report`` ignores it.
    """
    near = best_per_pose(scores, metric)
    rows = []
    for (lig, pose), g in near.groupby(["ligand", "pose"], sort=False):
        g = g.sort_values(metric)
        top = g.iloc[0]
        assigned = top["orientation_class"] if top[metric] <= max_rmsd else None
        span = top.get("span_min_trans")
        if min_span_trans is not None and span is not None and pd.notna(span) \
                and span < min_span_trans:
            assigned = None
        rows.append({"ligand": lig, "pose": pose, AFFINITY: top[AFFINITY],
                     "anchor_dist": top["anchor_dist"], "orientation": assigned,
                     "span_min_trans": span, "reference": top["reference"],
                     "rmsd": top[metric],
                     **{f"rmsd[{c}]": r for c, r in zip(g["orientation_class"], g[metric])}})
    out = pd.DataFrame(rows)
    if not out.empty:  # keep "unassigned" as None, not NaN
        out["orientation"] = pd.Series([r["orientation"] for r in rows], dtype=object)
    return out


# Smallest affinity gap that is evidence rather than noise, and the default for
# ``selection.min_margin`` in the config, which is what the pipeline passes. Measured on
# the 12 native pairs (2026-11-10): where the *wrong* class won it won by up to 1.49
# kcal/mol, and where the right class won it won by as little as 0.20. The two
# distributions overlap completely below 1.5, so a gap under this is reported as "both
# plausible, not separated". This is an observed floor, not a calibrated error model.
MIN_MARGIN = 1.5


def class_report(assigned: pd.DataFrame) -> pd.DataFrame:
    """Per orientation class: can the query adopt it, and how well does it score.

    One row per class that at least one pose was assigned to, best first. ``delta`` is
    how far that class's best pose trails the best class overall (0.0 for the leader),
    so the leader's margin is the smallest non-zero ``delta``. A class missing from the
    table was never reached -- that is a statement about this query, and it is the
    reason the report lists classes rather than naming one winner.
    """
    cols = ["orientation", "n_poses", "best_affinity", "best_rmsd", "reference",
            "pose", "ligand", "delta"]
    if assigned.empty or "orientation" not in assigned:   # nothing docked, or nothing scored
        return pd.DataFrame(columns=cols)
    ok = assigned[assigned["orientation"].notna()]
    if ok.empty:
        return pd.DataFrame(columns=cols)
    rows = []
    for cls, g in ok.groupby("orientation", sort=False):
        b = g.sort_values([AFFINITY, "rmsd"], ascending=[True, True]).iloc[0]
        rows.append({"orientation": cls, "n_poses": len(g),
                     "best_affinity": float(b[AFFINITY]), "best_rmsd": float(b["rmsd"]),
                     "reference": b["reference"], "pose": b.get("pose"),
                     "ligand": b.get("ligand")})
    out = pd.DataFrame(rows).sort_values("best_affinity").reset_index(drop=True)
    out["delta"] = out["best_affinity"] - out["best_affinity"].iloc[0]
    return out[cols]


def call_summary(report: pd.DataFrame, min_margin: float = MIN_MARGIN) -> dict:
    """What to say about a query: which classes are plausible, which scores higher.

    ``separated`` is the only claim of a difference, and it is false whenever the gap
    is under ``min_margin`` or only one class was reached at all -- in the latter case
    nothing was outscored, the alternative was simply never sampled.
    """
    if report.empty:
        return {"plausible": [], "top": None, "margin": None, "separated": False,
                "note": "no pose matched any reference orientation"}
    plausible = list(report["orientation"])
    top = plausible[0]
    margin = float(report["delta"].iloc[1]) if len(report) > 1 else None
    if margin is None:
        note = f"only {top} was reached; the other class was never sampled"
        separated = False
    elif margin < min_margin:
        separated = False
        note = (f"{top} scores best but leads {plausible[1]} by {margin:.2f} kcal/mol, "
                f"under the {min_margin:.1f} noise floor -- both plausible, not separated")
    else:
        separated = True
        note = f"{top} leads {plausible[1]} by {margin:.2f} kcal/mol"
    return {"plausible": plausible, "top": top, "margin": margin,
            "separated": separated, "note": note}


def winner(assigned: pd.DataFrame) -> pd.Series | None:
    """Best-scoring assigned pose across the panel, or None if nothing fits an orientation.

    Poses matching no reference are excluded before ranking, which is not cosmetic: on
    the 12 native pairs of ``scripts/exp_rigid_ensemble.py`` an unassigned pose tops the
    raw list 3 times, and ranking over assigned poses only is what takes the rule from
    7/12 to 10/12.
    """
    ok = assigned[assigned["orientation"].notna()]
    if ok.empty:
        return None
    return ok.sort_values([AFFINITY, "rmsd"], ascending=[True, True]).iloc[0]


def prior_tiers(scores: pd.DataFrame, max_core_rmsd: float,
                max_anchor_dist: float) -> pd.DataFrame:
    """The prior work's per-ligand two-tier selection, over all (pose, reference) rows."""
    kept = []
    for lig, g in scores.groupby("ligand", sort=True):
        tier1 = g[g["core_rmsd"] <= max_core_rmsd]
        if not tier1.empty:
            kept.append(tier1.sort_values([AFFINITY, "core_rmsd"]).assign(tier=1))
            continue
        tier2 = g[g["anchor_dist"] <= max_anchor_dist]
        if not tier2.empty:
            kept.append(tier2.sort_values(["anchor_dist", AFFINITY]).assign(tier=2))
    if not kept:
        return scores.iloc[0:0].assign(tier=pd.Series(dtype=int))
    return pd.concat(kept, ignore_index=True)
