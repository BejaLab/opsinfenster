"""Per-structure failures: one input that cannot be processed does not stop the batch.

A run over thousands of models used to end at the first structure some stage could not
handle, with no ``checks.tsv`` for any of them. Each per-structure stage now runs under a
guard: what fails is recorded with its stage and message, logged, and left out of what
follows; everything that worked is written; ``errors.tsv`` lists what did not, and the
command exits 1 at the end.

What concerns the whole batch -- a missing tool, the one DIAMOND search, the conformer
ensembles, a refused ``--resume`` -- is not guarded and still stops the run.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

ERRORS = "errors.tsv"


@dataclass(frozen=True)
class Failure:
    query: str
    path: Path
    stage: str       # prepare | checks | dock | section | snapshot
    error: str


def message(exc: BaseException) -> str:
    """The message as the user should read it: ours are RuntimeError and ValueError and
    say what went wrong; anything else is named, since its message alone may not."""
    text = str(exc).strip()
    if isinstance(exc, (RuntimeError, ValueError)) and text:
        return text
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__


class Failures:
    def __init__(self) -> None:
        self.items: list[Failure] = []

    def __bool__(self) -> bool:
        return bool(self.items)

    def __len__(self) -> int:
        return len(self.items)

    def failed(self, query: str) -> bool:
        return any(f.query == query for f in self.items)

    @contextmanager
    def guard(self, query: str, path: Path | str, stage: str,
              log: Callable[[str], None] = print) -> Iterator[None]:
        """Record an exception raised in the block instead of letting it through.

        ``Exception`` only: an interrupt still stops the run.
        """
        try:
            yield
        except Exception as exc:  # noqa: BLE001 -- recorded, reported, and exits 1
            f = Failure(query, Path(path), stage, message(exc))
            self.items.append(f)
            log(f"{query}: FAILED at {stage} -- {f.error}")

    def table(self) -> pd.DataFrame:
        return pd.DataFrame([{**asdict(f), "path": str(f.path)} for f in self.items],
                            columns=["query", "path", "stage", "error"])

    def write(self, out: Path) -> Path | None:
        """``errors.tsv`` if anything failed; a stale one from an earlier run is removed."""
        path = out / ERRORS
        if not self.items:
            path.unlink(missing_ok=True)
            return None
        out.mkdir(parents=True, exist_ok=True)
        self.table().to_csv(path, sep="\t", index=False)
        return path


def guard(failures: Failures | None, query: str, path: Path | str, stage: str,
          log: Callable[[str], None] = print):
    """``failures.guard(...)``, or no guard at all when ``failures`` is None.

    None is what scripts and tests that call the pipeline directly pass by default:
    for them an exception still propagates, as it always did.
    """
    return nullcontext() if failures is None else failures.guard(query, path, stage, log)
