"""Fenestration snapshots with PyMOL (port of prior-work/snapshot.py).

PyMOL is imported inside the function: it is a tier-1 dependency, needed for
pictures only, and its absence must not break anything else.

The prior script loaded the template session, superposed the query onto its
``XR`` object with ``super``, deleted XR and rendered a surface in the session's
stored view. That is kept; ``superpose=False`` skips the ``super`` for queries
that are already in the XR frame (the pipeline superposes once, with US-align).
"""

from __future__ import annotations

from pathlib import Path


def render(template: Path, query: Path, png: Path, ref_object: str = "XR",
           superpose: bool = True, width: int = 800, height: int = 600) -> Path:
    from pymol import cmd

    cmd.reinitialize()
    cmd.load(str(template))
    if ref_object not in cmd.get_names("objects"):
        raise ValueError(f"{template} has no object named {ref_object!r}")
    cmd.load(str(query), object="query", zoom=0)
    if superpose:
        cmd.super("query", ref_object)
    cmd.delete(ref_object)
    cmd.show_as("surface", "query")
    png.parent.mkdir(parents=True, exist_ok=True)
    cmd.ray(width=width, height=height)
    cmd.png(str(png))
    return png
