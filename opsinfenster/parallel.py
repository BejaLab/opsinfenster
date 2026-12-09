"""Several structures at once: ``--workers N`` runs the per-structure stages in N processes.

Each per-structure stage -- prepare, checks, section, snapshot, dock -- is a function of
one structure that returns its result. ``each`` runs such a function over every
structure, either here, one after another (no pool: what ``--workers 1`` means and what
scripts and tests get by default), or in a pool of processes. Either way the results
come back in input order and a structure that fails is handled the same way: recorded in
``failures`` with its stage, or, without ``failures``, raised.

Processes, not threads: the checks and the sections are Python and numpy, and PyMOL keeps
one global session per process, so threads would neither speed them up nor be safe.
Workers are spawned rather than forked, so no lock or thread state of this process is
copied into them. What the batch shares -- the one DIAMOND search, the conformer
ensembles, the files written at the end -- still runs here, once.

A worker's log lines are printed when its structure is done, all together, so the lines
of two structures never interleave. Docking gives each structure ``--jobs`` cores, so a
run uses up to ``workers x jobs``.
"""

from __future__ import annotations

import multiprocessing
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Executor, ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from opsinfenster.failures import Failure, Failures, guard


@contextmanager
def pool(workers: int | None) -> Iterator[Executor | None]:
    """A process pool of ``workers``, or None (run here, in order) for 1 or fewer."""
    if workers is None or workers <= 1:
        yield None
        return
    ex = ProcessPoolExecutor(int(workers), mp_context=multiprocessing.get_context("spawn"))
    try:
        yield ex
    finally:
        ex.shutdown(wait=True, cancel_futures=True)


# One unit of work: the structure's name and input path (for the log and errors.tsv),
# then the arguments of the stage function. ``log`` is passed as a keyword.
Job = tuple[str, Path | str, tuple]


def _remote(fn: Callable, name: str, path: Path | str, args: tuple, stage: str,
            guarded: bool) -> tuple[Any, list[str], list[Failure]]:
    """In a worker: run one job, keep its log lines, and record a failure if guarded."""
    lines: list[str] = []
    fails = Failures() if guarded else None
    result = None
    with guard(fails, name, path, stage, lines.append):
        result = fn(*args, log=lines.append)
    return result, lines, fails.items if fails is not None else []


def each(ex: Executor | None, fn: Callable, jobs: Sequence[Job], stage: str,
         failures: Failures | None = None,
         log: Callable[[str], None] = print) -> list[Any]:
    """``fn(*args, log=...)`` for every job; the results in input order.

    A job that fails gives None in its place, and is recorded in ``failures`` -- in input
    order, whatever order the workers finished in. Without ``failures`` the first
    exception propagates, as it does without a pool. ``fn`` must return something other
    than None when it succeeds, and in a pool it and its arguments must pickle: a
    module-level function, and data rather than open handles.
    """
    if ex is None:
        results = []
        for name, path, args in jobs:
            r = None
            with guard(failures, name, path, stage, log):
                r = fn(*args, log=log)
            results.append(r)
        return results

    futures = {ex.submit(_remote, fn, name, path, args, stage, failures is not None): i
               for i, (name, path, args) in enumerate(jobs)}
    results: list[Any] = [None] * len(jobs)
    failed: list[list[Failure]] = [[] for _ in jobs]
    for fut in as_completed(futures):
        i = futures[fut]
        results[i], lines, failed[i] = fut.result()
        for line in lines:
            log(line)
    if failures is not None:
        for f in failed:
            failures.items.extend(f)
    return results
