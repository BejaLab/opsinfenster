# opsinfenster

Does this rhodopsin have a carotenoid antenna site?

`opsinfenster` takes rhodopsin structures — experimental or predicted — and assesses
each one for its potential to bind a carotenoid antenna the way PR-XR-clade rhodopsins
do. It measures the **fenestration**, the lipid-facing opening at XR 156 (= BR 138)
through which the antenna reaches the retinal pocket; it then docks a panel of
carotenoids and reports which of the two known binding **orientations** the groove can
adopt, and how well each one scores.

The reasoning, the measurements and every threshold's provenance live in
[`PLAN.md`](PLAN.md); this file is how to run it.

## Status

Honest version, as of 2026-11-11:

| | |
|---|---|
| `opsinfenster check` | **works** — TM completeness, fenestration, XR 156, the retinal lysine, the gate |
| `opsinfenster dock` | **works** — ensembles, smina, orientation classes, per-class report |
| `opsinfenster run` | **works** — check, gate, then dock whatever passed |
| `opsinfenster doctor` | **works** — which external tools were found and what each enables |
| clade call, TM3 motif, critical positions | not implemented (milestone 3) |
| retinal pocket detection, snapshots | not implemented (milestone 4) |
| `calibrate`, `build-refs`, `fengeom`, `report.xlsx` | not implemented (milestones 5–7) |

Commands that are not implemented say so and exit 3; they never pretend to have run.
`check` and `run` print what they did **not** check, for the same reason.

## Install

Two conda prefixes, because smina is built against a 2023 boost and would drag the whole
stack back with it (see the note in `environment-smina.yaml`). They never share a
process — only a file path.

```sh
conda env create -f environment.yaml -p ./env
conda env create -f environment-smina.yaml -p ./env-smina
conda activate ./env
pip install -e .
opsinfenster doctor
```

`doctor` prints every external program it found, its version and where it came from, and
says what a missing one disables:

| program | needed for |
|---|---|
| **USalign** | superposition into the XR frame; everything else depends on it |
| **smina** | docking |
| **obabel** | the rigid-chain ligand PDBQT (ships inside smina's prefix) |
| diamond | the clade call (milestone 3) |
| fpocket, PyMOL | pocket detection and snapshots (milestone 4) |

`check` needs US-align alone, so it runs on a machine with no docking software at all.

## Quick start

```sh
# the whole thing: check, gate, dock what passed
opsinfenster run my_model.cif -o out -j 8

# checks only -- fast, no docking, says what the gate would decide
opsinfenster check *.cif -o out

# docking only, for structures already checked elsewhere
opsinfenster dock my_model.cif -o out -L ZEA -L LUT
```

Useful options: `-L/--ligand` restricts the carotenoid panel, `--chain` picks a chain,
`-j` is handed to smina as `--cpu`, and `--resume` reuses the conformer ensembles and
docked poses already in `OUT`.

**Cost.** The expensive part is docking: the default panel is nine carotenoids × 20
conformers = 180 smina runs per structure, ~25 s each. Generating the ensembles takes
another ~3–6 min per carotenoid, once per run. Use `-L` while exploring.

### What comes out

| file | one row per | holds |
|---|---|---|
| `checks.tsv` | query | chain, TM-score and RMSD to the frame, retinal, per-TM completeness, per-TM CA RMSD to the frame, the bottleneck and its route, XR 156, the retinal lysine, the gate decision, flags |
| `calls.tsv` | query | whether it was docked and why not, the plausible classes, the leader, the margin, whether they are separated |
| `classes.tsv` | query × orientation class | pose count, best affinity and RMSD, which reference it matched, the gap to the leader |
| `poses.tsv.gz` | pose | every pose with its class assignment and distances to every reference |

plus `receptors/`, `conformers/`, `docking/` and a `run.json` recording the parameters
the directory was built with. Nothing is reused silently: a rerun regenerates
everything unless `--resume`, and a resume into a directory built with other parameters
is refused.

## How it decides

### The fenestration, and the gate

Every reference antenna traces a **route** through the groove; the routes are fixed in
the XR frame, so they are identical for every query and only the query's atoms change.
The **bottleneck** is the widest probe that still passes within 9 Å of XR 156 — the
opening itself, not the whole groove. Measured on all 66 structures whose answer is
known (`opsinfenster/data/fenestration_calibration.tsv`):

| | n | bottleneck |
|---|---|---|
| crystal complexes holding an antenna | 9 | 1.59–2.41 Å |
| models of known binders | 12 | 1.16–1.95 Å |
| known closed | 25 | −0.88–0.03 Å |

The default cutoff, 1.0 Å, sits in that 1.13 Å gap. The measure responds to the one
substitution that opens the groove in **19 of 19** WT→opener pairs, and the closing
control reverses it.

The **gate** is the only thing here that stops work rather than annotating it, so it is
deliberately narrow — four conditions skip docking:

- no fenestration;
- TM5 or TM6 incomplete (< 0.9 of the XR span aligned);
- TM5–TM6 more than 2.6 Å CA RMSD from the frame, which is **not** a statement about the
  protein: both the fenestration routes and the orientation references are read in that
  frame, so a displaced groove cannot be measured. Such a structure is reported as
  *unreadable*, not as closed.

Everything else — a distant structure, a missing retinal lysine, an odd residue at 156,
an input without retinal, gaps outside TM5/TM6 — is a **flag**, and the structure is
docked anyway. A flag that stopped a run would hide the cases worth looking at.

### Docking, and what gets reported

The conjugated chain is docked **rigid**: smina has no torsional potential, so with
every bond free it twists the polyene into conformations that cannot exist (37 % of
main-chain torsions beyond 30° against 6 % in real complexes). The chain therefore goes
into a rigid PDBQT `ROOT` and its conformational freedom comes from docking an
**ensemble** instead — conformers filtered to the shape envelope of the eight real
antenna complexes.

The report then names, per query, **every orientation class the groove reached**, with
its best affinity and the reference it matched, rather than one winner:

- **separated** — the leader clears the noise floor;
- **both plausible, not separated** — gap under `selection.min_margin` (1.5 kcal/mol,
  measured: the *wrong* class has won by as much as 1.49, the right one by as little as
  0.20);
- **only one class reached** — the other was never sampled; nothing was outscored.

On the 12 native protein–antenna pairs this gives 2 separated (both correct), 3
single-class and 7 unseparated. That is a weaker claim than the 10/12 a winner-takes-all
rule reports, and it is the claim the data support. Note also that the NQ class rests on
a **single** reference, 9JOW, which is itself NM-R3 — so "NQ" currently means "resembles
9JOW", and the per-class table always names the reference it matched.

## Configuration

Everything tunable is in `opsinfenster/default_config.yaml`, with the provenance of each
number in a comment beside it. A user file is merged over it key by key:

```sh
opsinfenster run model.cif -o out -c my.yaml
```

Unknown keys are an error, so a typo cannot silently fall back to a default.

## Reference data

Built once and shipped inside the package (`opsinfenster/data/`), never fetched at run
time: the XR (3DDL) frame with the eight reference antennas and the shared docking box,
the carotenoid panel, the XR transmembrane spans, the curated reference structures and
critical positions, AlphaFold 3 models of every reference, and the fenestration
calibration table. `scripts/build_*.py` and `scripts/measure_*.py` regenerate each of
them; `scripts/exp_*.py` are the experiments PLAN.md cites.

## Development

```sh
pytest -q                     # the suite; -m "not slow" skips the ones that run smina
ruff check opsinfenster tests
```

## Licence

BSD-3-Clause. See [`LICENSE`](LICENSE). Literature behind the reference data and the
thresholds is in [`REFERENCES.md`](REFERENCES.md).
