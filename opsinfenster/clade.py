"""The PR-XR clade call: DIAMOND against the bundled atlas representatives.

The scope of this tool is the PR-XR clade, so the only question is whether a query
belongs -- not which family it is. **Neither structure nor the bundled references can
answer it.** TM-score is flat at 0.70-0.85 across all microbial rhodopsins, and identity
to the bundled reference structures was falsified by the first external query:
`LC531_RS14850` (*Hymenobacter psoromatis*, atlas family P6) is a genuine PR-XR-like
member at 28.6% identity to every reference, below every out-group threshold, and the
atlas matched it at 100%. So the call is made against a set drawn
from the atlas at build time (`scripts/build_clade_set.py`) and bundled with the
package; the atlas is never contacted at run time.

**The set** is one representative per 90% protein cluster for PR-XR-like domains and per
50% cluster for every other class, from atlas data commit 223b51d (2026-12-08): 89 269 rhodopsin
domains, of which 71 028 are PR-XR-like (2026-12-14, user; until then 50% clusters for
every class, 52 053 domains of an earlier release, which this one clusters far more
coarsely -- see `scripts/build_clade_set.py`). `scripts/validate_clade_set.py` measures
what the sampling costs on atlas members held out by construction.

**Where XR 156 is, from the sequence.** Each representative carries its own BR 138
(= XR 156), read from the atlas's master alignment when the set was built. The hit's
alignment then says roughly where the query's XR 156 is by sequence alone
(``Hit.br138_span``, read over two helical turns, as a pairwise alignment is not to be
trusted at one position), which ``checks.assess`` holds against the structural
alignment as a sanity check: a fragment of two or three helices can be superposed a
whole helix away, and its sequence cannot.

**Both sides are always reported.** The two classes are searched as separate databases,
one hit each, so the best PR-XR-like and the best non-PR-XR-like hit come back side by
side and a near-tie is visible rather than hidden behind a top-hit label. Low identity
to everything is its own answer: below ``FAR`` the query is outside what the atlas
knows, and the call is reported as uncertain rather than negative.

The DIAMOND databases are built into a user cache on first use (``$OPSINFENSTER_CACHE``,
else ``$XDG_CACHE_HOME/opsinfenster``, else ``~/.cache/opsinfenster``) and keyed by the
content of the FASTA and the DIAMOND version: the database format is tied to the
version, so a different DIAMOND rebuilds rather than fails.
"""

from __future__ import annotations

import gzip
import hashlib
import os
import subprocess
import tempfile
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from opsinfenster import resources

PR_XR_CLASS = "PR-XR-like_rhodopsins"
FAR = 30.0          # % identity below which the query is outside what the atlas knows
SIDES = ("pr_xr", "other")
BUNDLED = "clade_representatives.faa.gz"
# How hard DIAMOND searches, and with what. `--ultra-sensitive` until 2026-12-14: over the
# PR-XR side of this set (71 028 sequences) its seed index alone held 4.6-5.1 GB whatever
# the block size, and a test run that searched it repeatedly left a 30 GB workstation
# unusable. `--very-sensitive` holds 0.9 GB and gives the same best hit for 35 of the 37
# bundled references; the other two are out-groups (ASR, HsBR) whose nearest PR-XR-like
# hit moves by under 2.5 identity points. Queries go in chunks: at `--ultra-sensitive`
# 5 871 queries in one call exhausted 42 GB of temporary space (PLAN.md).
SENSITIVITY = "very-sensitive"
THREADS = min(8, os.cpu_count() or 1)
CHUNK = 500
# How far along the representative from its BR 138 the alignment is read to place XR 156
# (``Hit.br138_span``): two helical turns. On 136 Antarctic models it puts BR 138 within
# one residue of where opsinmaphmm does, wherever opsinmaphmm places it, at any window
# from 3 to 10 (2026-12-15); read at BR 138 alone, one gap made it four.
REGISTER_WINDOW = 7


@dataclass(frozen=True)
class Hit:
    """One DIAMOND hit on a bundled representative."""
    cls: str
    family: str
    record: str            # the atlas record: source|record_id/start-end
    pident: float
    qcov: float
    evalue: float
    br138: int | None = None    # the representative's own BR 138, 1-based in its sequence
    qstart: int = 0             # 1-based starts of the aligned segments
    sstart: int = 0
    qaln: str = ""              # the alignment, with gaps
    saln: str = ""

    @property
    def pr_xr(self) -> bool:
        return self.cls == PR_XR_CLASS

    def label(self) -> str:
        return f"{self.family} ({self.record}) {self.pident:.1f}% id, {self.qcov:.0f}% cov"

    def _pairs(self) -> list[tuple[int | None, int | None]]:
        """The alignment as (query, subject) positions, 1-based, None for a gap."""
        out, q, s = [], self.qstart, self.sstart
        for a, b in zip(self.qaln, self.saln):
            out.append((q if a != "-" else None, s if b != "-" else None))
            q += a != "-"
            s += b != "-"
        return out

    def br138_span(self, window: int = REGISTER_WINDOW) -> tuple[int, int, int] | None:
        """The query residues the alignment can put at the representative's BR 138.

        A pairwise alignment is not to be read at a single position: an indel next to BR
        138 is placed on one side of it or the other by little more than chance, and the
        query residue facing BR 138 moves by the indel's length with it (k141_207461: a
        four-residue gap put the residue opsinmaphmm places at BR 138 four before it).
        So every aligned pair within ``window`` residues of BR 138 on the representative
        places BR 138 on the query along its own diagonal, and the span runs from the
        first of these places to the last: an indel inside the window widens it instead of
        shifting it. Returns ``(first, last, slack)``, 1-based query positions, which
        may lie outside the query; slack is 0 unless no pair falls inside the window, and
        BR 138 is then carried from the nearest aligned pair, slack being how far. None
        without a BR 138 or an alignment.
        """
        pairs = [(q, s) for q, s in self._pairs() if q is not None and s is not None]
        if self.br138 is None or not pairs:
            return None
        near = [q - s for q, s in pairs if abs(s - self.br138) <= window]
        if near:
            return self.br138 + min(near), self.br138 + max(near), 0
        q, s = min(pairs, key=lambda p: abs(p[1] - self.br138))
        return q + self.br138 - s, q + self.br138 - s, abs(s - self.br138)

    def offset(self, query_pos: int, window: int = REGISTER_WINDOW) -> tuple[int, int] | None:
        """How far ``query_pos`` lies from the span ``br138_span`` puts at BR 138.

        Returns ``(offset, slack)``: query residues from the nearer end of the span,
        negative before it, 0 inside it, and the span's slack. None as ``br138_span``.
        """
        got = self.br138_span(window)
        if got is None:
            return None
        lo, hi, slack = got
        return (query_pos - hi if query_pos > hi else query_pos - lo if query_pos < lo
                else 0), slack


@dataclass(frozen=True)
class Call:
    """The clade call for one query: the best hit on each side, and what follows."""
    best_pr_xr: Hit | None
    best_other: Hit | None

    @property
    def best(self) -> Hit | None:
        hits = [h for h in (self.best_pr_xr, self.best_other) if h is not None]
        return max(hits, key=lambda h: h.pident) if hits else None

    def placing(self) -> Hit | None:
        """The hit that places XR 156 from the sequence: the nearer one with a BR 138."""
        hits = [h for h in (self.best_pr_xr, self.best_other)
                if h is not None and h.br138 is not None and h.qaln]
        return max(hits, key=lambda h: h.pident) if hits else None

    @property
    def is_pr_xr(self) -> bool | None:
        """True, False, or None when nothing in the atlas is close enough to say."""
        b = self.best
        if b is None or b.pident < FAR:
            return None
        return b.pr_xr

    @property
    def margin(self) -> float | None:
        """Identity of the winning side minus the other, when both were hit."""
        if self.best_pr_xr is None or self.best_other is None:
            return None
        return abs(self.best_pr_xr.pident - self.best_other.pident)

    def why(self) -> str:
        b = self.best
        if b is None:
            return "no hit in the bundled representative set"
        if b.pident < FAR:
            return (f"uncertain: nearest is {b.label()}, below {FAR:.0f}% -- the query is "
                    "outside what the atlas knows")
        side = "PR-XR" if b.pr_xr else f"not PR-XR ({b.cls})"
        m = f", {self.margin:.1f} points over the other side" if self.margin is not None else ""
        return f"{side}: {b.label()}{m}"


def cache_dir() -> Path:
    env = os.environ.get("OPSINFENSTER_CACHE")
    if env:
        return Path(env).expanduser()
    base = os.environ.get("XDG_CACHE_HOME")
    return (Path(base).expanduser() if base else Path.home() / ".cache") / "opsinfenster"


def representatives(path: Path | None = None) -> Path:
    return Path(path) if path is not None else resources.data_path(BUNDLED)


def _fingerprint(path: Path, diamond: Path) -> str:
    h = hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]
    v = subprocess.run([str(diamond), "version"], capture_output=True, text=True,
                       check=False).stdout.strip()
    return h + "-" + hashlib.sha256(v.encode()).hexdigest()[:6]


def _split(faa: Path, out: dict[str, Path]) -> None:
    """Write the representatives into one FASTA per side, by the header's class."""
    handles = {s: open(out[s], "w") for s in SIDES}         # noqa: SIM115
    try:
        side = None
        with gzip.open(faa, "rt") as fh:
            for line in fh:
                if line.startswith(">"):
                    cls = line[1:].split()[1] if len(line.split()) > 1 else ""
                    side = "pr_xr" if cls == PR_XR_CLASS else "other"
                if side is not None:
                    handles[side].write(line)
    finally:
        for h in handles.values():
            h.close()


@cache
def databases(diamond: Path, faa: Path | None = None) -> dict[str, Path]:
    """The two DIAMOND databases, built into the user cache on first use.

    Keyed by the content of the FASTA and the DIAMOND version, so a changed set or a
    different DIAMOND rebuilds instead of silently searching the wrong thing.
    """
    faa = representatives(faa)
    key = _fingerprint(faa, diamond)
    d = cache_dir() / "clade" / key
    dbs = {s: d / f"{s}.dmnd" for s in SIDES}
    if all(p.is_file() for p in dbs.values()):
        return dbs
    d.mkdir(parents=True, exist_ok=True)
    # Built beside its destination, not in /tmp: os.replace cannot cross filesystems,
    # and the cache and /tmp are on different ones on the lab server.
    with tempfile.TemporaryDirectory(dir=d, prefix=".build-") as tmp:
        parts = {s: Path(tmp) / f"{s}.faa" for s in SIDES}
        _split(faa, parts)
        for s in SIDES:
            built = Path(tmp) / f"{s}.dmnd"
            subprocess.run([str(diamond), "makedb", "--in", str(parts[s]),
                            "--db", str(built.with_suffix("")), "--quiet"], check=True)
            # Move into place only once it is whole: a database half-written by an
            # interrupted build would pass the is_file() check above for ever after.
            os.replace(built, dbs[s])
    return dbs


def _search(sequences: dict[str, str], db: Path, diamond: Path,
            sensitivity: str) -> dict[str, Hit]:
    names = list(sequences)
    out = {}
    for i in range(0, len(names), CHUNK):
        out.update(_search_chunk({n: sequences[n] for n in names[i:i + CHUNK]}, db,
                                 diamond, sensitivity))
    return out


def _search_chunk(sequences: dict[str, str], db: Path, diamond: Path,
                  sensitivity: str) -> dict[str, Hit]:
    with tempfile.TemporaryDirectory() as tmp:
        q = Path(tmp) / "q.faa"
        q.write_text("".join(f">{n}\n{s}\n" for n, s in sequences.items()))
        hits = Path(tmp) / "hits.tsv"
        subprocess.run([str(diamond), "blastp", f"--{sensitivity}", "-k", "1", "--quiet",
                        "--threads", str(THREADS), "--tmpdir", tmp,
                        "-q", str(q), "-d", str(db), "-o", str(hits), "--outfmt", "6",
                        "qseqid", "stitle", "pident", "qcovhsp", "evalue", "qstart",
                        "sstart", "qseq_gapped", "sseq_gapped"], check=True)
        out = {}
        for line in hits.read_text().splitlines():
            name, title, pident, qcov, evalue, qstart, sstart, qaln, saln = line.split("\t")
            fields = title.split()
            # the sixth header field, since 2026-12-14: the representative's BR 138
            br = fields[5] if len(fields) > 5 else "-"
            out[name] = Hit(cls=fields[1], family=fields[2], record=fields[3],
                            pident=float(pident), qcov=float(qcov), evalue=float(evalue),
                            br138=int(br) if br.isdigit() else None,
                            qstart=int(qstart), sstart=int(sstart), qaln=qaln, saln=saln)
    return out


def call(sequences: dict[str, str], diamond: Path, faa: Path | None = None,
         sensitivity: str = SENSITIVITY) -> dict[str, Call]:
    """Per sequence: the best PR-XR-like and best non-PR-XR-like representative."""
    dbs = databases(Path(diamond), faa)
    found = {s: _search(sequences, dbs[s], Path(diamond), sensitivity) for s in SIDES}
    return {n: Call(found["pr_xr"].get(n), found["other"].get(n)) for n in sequences}
