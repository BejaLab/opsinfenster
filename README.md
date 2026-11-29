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

Honest version, as of 2026-11-26:

| | |
|---|---|
| `opsinfenster check` | **works** — TM completeness, fenestration, XR 156, XR 160, the retinal lysine, the PR-XR clade and candidacy call, the gate, fenestration snapshots, and the cross-section of every structure's opening |
| `opsinfenster dock` | **works** — ensembles, smina, orientation classes, per-class report |
| `opsinfenster run` | **works** — check, gate, then dock whatever passed |
| `opsinfenster doctor` | **works** — which external tools were found and what each enables |
| `opsinfenster fengeom` | **works** — the cross-section of each fenestration, its area and outline, and where it sits on a bundled reference map (`--base af3` or `--base all`, fitted once); `--base inputs` keeps the exploratory fit-on-the-inputs mode, with `-p` to project |
| clade call | **works** — DIAMOND against 52 053 atlas representatives bundled with the package; no network, no database |
| TM3 motif, critical positions | not implemented (the rest of milestone 3) |
| retinal pocket detection | not implemented (milestone 4) |
| `calibrate`, `build-refs`, `report.xlsx` | not implemented (milestones 5–6) |

Commands that are not implemented say so and exit 3; they never pretend to have run.
`check` and `run` print what they did **not** check, for the same reason.

One structure that cannot be processed does not stop the others. What fails at a
per-structure stage (prepare, checks, docking, section, snapshot) is listed in
`errors.tsv` and left out of the stages after it; everything else is written as usual,
and the command exits 1 at the end. What concerns the whole batch -- a missing tool, the
DIAMOND search, the conformer ensembles, a refused `--resume` -- still stops the run at
once, also with exit 1 but without `errors.tsv`.

## Install

One conda env, plus one script that adds smina to it:

```sh
conda env create -f environment.yaml -p ./env      # or -n opsinfenster for a shared install
conda activate ./env
pip install -e .                                   # `pip install .` for a shared install
scripts/install_smina.sh                           # into the active env; or pass its prefix
opsinfenster doctor
```

smina cannot be solved into the env itself: it is built against a 2023 boost and would
drag the whole stack back with it (see the note in `environment-smina.yaml`). The script
gives it a prefix of its own nested at `<env>/opt/smina` and puts `smina` and `obabel`
launchers in `<env>/bin`, so they are on PATH whenever the env is active and are found
from the interpreter's prefix when it is not. Removing the env removes smina; re-running
the script refreshes it. It takes about a minute, once.

`doctor` prints every external program it found, its version and where it came from, and
says what a missing one disables:

| program | needed for |
|---|---|
| **USalign** | superposition into the XR frame; everything else depends on it |
| **smina** | docking |
| **obabel** | the rigid-chain ligand PDBQT (ships inside smina's prefix) |
| diamond | the PR-XR clade call, and the reference labels on the shape map |
| PyMOL | fenestration snapshots (skipped with a note when missing) |
| fpocket | pocket detection (milestone 4) |

`check` needs US-align alone, so it runs on a machine with no docking software at all.

**The first clade call is slower.** The 52 053 atlas representatives ship as a gzipped
FASTA; the DIAMOND databases built from them go to a cache (`$OPSINFENSTER_CACHE`, else
`$XDG_CACHE_HOME/opsinfenster`) on first use, keyed by the content of the set and the
DIAMOND version, and every later run reuses them. Nothing is fetched, ever — the atlas
is not contacted at run time.

## Quick start

```sh
# the whole thing: check, gate, dock what passed
opsinfenster run my_model.cif -o out -j 8

# checks only -- fast, no docking, says what the gate would decide
opsinfenster check *.cif -o out

# docking only, for structures already checked elsewhere
opsinfenster dock my_model.cif -o out -L ZEA -L LUT

# the shape of the opening, and where it sits among the references
opsinfenster fengeom *.cif -o out --base af3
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
| `checks.tsv` | query | chain, TM-score and RMSD to the frame, retinal, per-TM completeness, per-TM CA RMSD to the frame, the channel (radius, tightest point, lining atom, the three plane residues), the route bottleneck and its route, XR 156, XR 160, the retinal lysine, the gate decision, flags |
| `snapshots/<query>_face.png`, `_section.png` | query | the fenestration from the lipid side and in cross-section through the bottleneck, same camera and scale for every query; `views.json` holds the cameras and each section's cut depth (PLAN.md §8) |
| `calls.tsv` | query | whether it was docked and why not, the plausible classes, the leader, the margin, whether they are separated |
| `classes.tsv` | query × orientation class | pose count, best affinity and RMSD, which reference it matched, the gap to the leader |
| `poses.tsv.gz` | pose | every pose with its class assignment and distances to every reference |
| `sections.tsv`, `outlines.tsv`, `sections.png` | query (`check`, `run`, `fengeom`) | the cross-section of the opening in the structure's own CA plane at XR 156/160/204: its status, area, what was cut as the exit, and the outline itself. Measured whatever the gate decides — a shut groove has a cross-section too, a much smaller one |
| `errors.tsv` | failure (only when something failed) | the query, its input path, the stage it failed at, and the message. A query that failed before its checks has no row in `checks.tsv`; one that failed in docking is in `calls.tsv` as `docking failed: ...`; one whose section failed is in `sections.tsv` as `failed` |
| `scores.tsv`, `axes.tsv`, `nearest.tsv`, `shape_map.png` | reference and query (`fengeom`) | where each structure sits on the reference map, the variance each axis explains, and each query's nearest references by the distance between outlines |

plus `receptors/`, `conformers/`, `docking/` and a `run.json` recording the parameters
the directory was built with. Nothing is reused silently: a rerun regenerates
everything unless `--resume`, and a resume into a directory built with other parameters
is refused.

## How it decides

### The fenestration, and the gate

**The channel** (`opsinfenster/channel.py`, what the gate reads). The CAs of the query's
residues at XR 156, 160 and 204 define a plane, in the query's own coordinates. A
channel exists when empty space crosses the wall from 0.5 Å inside that plane to 2.5 Å
outside it, near the axis and enclosed by protein, and from there reaches the lipid.
Its radius is the widest probe that makes it through. On the same 66 structures:

| | n | channel |
|---|---|---|
| known binders (crystals and models) | 21 | all have one, 1.80–2.25 Å |
| known closed | 25 | 22 have none; the other three ≤ 1.30 Å |

The default cutoff is 1.55 Å. The superposition only has to say which residues are XR
156, 160 and 204, so the measure does not depend on how close the query is to XR.

**The route bottleneck** (`opsinfenster/fenestration.py`, reported alongside; the gate
reads it with `gate.fenestration_measure: route`). Every reference antenna traces a **route** through the groove; the routes are fixed in
the XR frame, so they are identical for every query and only the query's atoms change.
The **bottleneck** is the widest probe that still passes within 9 Å of XR 156 — the
opening itself, not the whole groove. Measured on all 66 structures whose answer is
known (`opsinfenster/data/fenestration_calibration.tsv`):

| | n | bottleneck |
|---|---|---|
| crystal complexes holding an antenna | 9 | 1.59–2.41 Å |
| models of known binders | 12 | 1.16–1.95 Å |
| known closed | 25 | −0.88–0.03 Å |

Its cutoff, 1.0 Å, sits in that 1.13 Å gap. The measure responds to the one
substitution that opens the groove in **19 of 19** WT→opener pairs, and the closing
control reverses it.

The **gate** is the only thing here that stops work rather than annotating it, so it is
deliberately narrow — three conditions skip docking:

- no fenestration;
- TM5 incomplete (< 0.9 of the XR span aligned);
- TM6 incomplete.

Everything else — a distant structure, TM5–TM6 far from the frame, a missing retinal
lysine, an odd residue at 156 or 160, an input without retinal, gaps outside TM5/TM6 —
is a **flag**, and the structure is docked anyway. A flag that stopped a run would hide
the cases worth looking at.

TM5–TM6 distance from the frame was a fourth condition until 2026-11-12. It turned out
to measure distance from SrXR — which *is* the frame — so it tracked family rather than
readability and rejected proteorhodopsins as a family, including canonical GPR and BPR;
and all seven structures it ever rejected were read correctly as closed anyway. It is
reported and flagged now, never a reason to stop.

### Is it a PR-XR protein at all? The candidacy call

A separate question from the gate, and deliberately not merged with it. A **candidate**
is a protein of the PR-XR clade carrying **G or A at XR 156**:

- **the clade** comes from a DIAMOND search against 52 053 atlas representatives
  bundled with the package — the PR-XR-like and the other classes as two databases, one
  hit each, so the best hit on each side always comes back and a near-tie shows. Below
  30 % identity to everything the answer is *uncertain*, not negative: the query is
  outside what the atlas knows. Identity to the bundled reference *structures* cannot
  do this job — a real clade member has been seen at 28.6 % (PLAN.md §11);
- **G or A at 156**: every one of the twelve known binders carries G there and every
  known non-binder carries W, Y or F. No bundled structure carries A; it is admitted as
  the only other residue small enough to leave the groove open.

It is **not** the gate. A protein that fails candidacy is still docked and still
reported — what candidacy decides is which structures `fengeom` places on the reference
map, where the axes are a comparison between antenna grooves and mean nothing for a
protein of another kind. The call is three-valued: without DIAMOND, or with no residue
aligned to 156, it is *not determined* rather than "no".

### The second residue of the opening, XR 160

One helical turn along TM5 from the fenestration position. Over the 70 structures
measured it separates the classes completely:

| | n | residue at XR 160 |
|---|---|---|
| antenna binders | 21 | **T ×10, G ×10, A ×1** |
| opener constructs, non-fenestrated wild types, closed PR crystals | 42 | M ×32, C ×6, … |

and the T/G split is by family — XR-family binders carry T, every proteorhodopsin
antenna binder carries G. It is also what *stops* the openers that fail: it is named as
the bottleneck residue in 7 of the 9 PR openers that stay shut.

`check` reports it and flags anything outside T/G/A. It **never** gates: a groove that
is open with the wrong residue there is still docked, because the claim is a
correlation over 70 structures, not a mechanism that has been tested.

### Docking, and what gets reported

The conjugated chain is docked **rigid**: smina has no torsional potential, so with
every bond free it twists the polyene into conformations that cannot exist (37 % of
main-chain torsions beyond 30° against 6 % in real complexes). The chain therefore goes
into a rigid PDBQT `ROOT` and its conformational freedom comes from docking an
**ensemble** instead — conformers filtered to the shape envelope of the eight real
antenna complexes.

That envelope has one blind spot, closed separately. Its four axes measure how far a
torsion is **from planarity**, which makes 0° and 180° the same number, so a *cis* bond
reads as perfectly planar and passes every one of them; `max_broken` then counts broken
torsions without caring where they are, and a conformer can spend its whole allowance
kinking the middle of the chain while the real antennas spend theirs at the ring joints.
So a separate condition applies between the two extreme chain methyls — C19 on C9 and
C19' on C9' — where the conjugated system is uninterrupted: every main-chain torsion
there must stay at least `min_span_trans` (90°) away from cis. Nine-cis or 13-cis is a
different compound, and an s-cis interior single bond is a kink that breaks the
conjugation the chromophore exists for; the ring joints, which legitimately vary (6-s-cis
is normal, and the references sit at 37–83° there), are outside the stretch and
untouched. Measured on the reference carotenoids the interior torsions sit at
157.0–178.3°, so the rule could be tightened to ~150° before it reached real antenna
geometry. It applies twice: `ensemble.envelope.min_span_trans` keeps such conformers out
of an ensemble, and `selection.min_span_trans` leaves such poses unassigned, so a run
already docked can be re-filtered from `poses.tsv.gz` without docking anything again.
One reference fails it — 9JOU's deposited zeaxanthin, whose chain is modelled with two
cis double bonds in its primed half (0.34°). It remains a scoring reference; only its
*shape* is excluded from the conformer envelope.

**Receptor side chains.** An AlphaFold model is folded *apo*, so nothing holds the
antenna groove open and side chains can relax into it. The test that shows this has to be
**paired** — the same protein as crystal and as model, each measured against *its own*
antenna. For the six proteins with both (`scripts/measure_apo_intrusions.py`), the crystal
baseline is tight: the closest TM5/TM6 side chain is 3.11–3.65 Å in all six, an ordinary
contact. So a model side chain inside 2.5 Å is the model's error, and there are four:

| | XR | residue | model | crystal | CA moves | error is |
|---|---|---|---|---|---|---|
| psXR | 198 | PHE214 | 0.68 Å, chi1 −71 | 3.55 Å, chi1 −177 | 0.13 Å | **rotamer** |
| NM-R1 | 157 | LEU143 | 1.35 Å, chi2 +65 | 3.97 Å, chi2 +169 | 2.52 Å | both |
| Kin4B8 | 153 | LEU150 | 2.39 Å | 4.31 Å | 2.66 Å | backbone |
| HeimdallR1 | 164 | PHE149 | 2.36 Å | 3.35 Å | 0.43 Å | packing |

`--flexres` moves side chains and not backbone, so only psXR's is a case it repairs
outright — worth knowing before reading too much into a flexible run. The positions are
still the right ones to release, because the openers show the rotamer version of the same
thing: at XR 153 every crystal sits 3.42–5.34 Å clear, while ten of the 20 opener models
carry TRP there at chi1 *gauche*− (−67 to −93°) and 1.06–2.15 Å — and the one crystal with
TRP at that position (NM-R1) puts it at *gauche*+ (+72°) and 4.9 Å clear. Same residue,
different rotamer well, 3 Å of clearance between them.

So a side chain is handed to smina as flexible (`--flexres`, config `flex:`) when it is
in **TM5 or TM6**, has an atom **inside the docking box**, and aligns to one of
`flex.positions` — **153, 157, 198**. Over the 20 double openers that releases a median of
2. The choice is written to `flexible.tsv` beside the results, because a run is not
reproducible if it exists only in the command line.

Two routes were tried first and are **off by default because they were measured not to
work**, not merely because they are unproven:

- **pLDDT** (`max_plddt`) — of the 125 in-box side chains overlapping a reference antenna
  across the 20 openers, exactly **one** scores under 80, and pLDDT ranks against intrusion
  depth at **−0.18, the wrong sign**: groove liners are buried and therefore confident,
  while the residues pLDDT flags are solvent-facing helix ends (XR 186/187 in 12 of 20
  models) 9–14 Å from any antenna. psXR PHE214 at 76.2 was the exception, not the rule.
- **clearance to any reference** (`max_clearance`) — the eight references are superposed, so
  their union is a volume no single protein binds. Against it the crystals read 0.94–1.61 Å
  and the models 0.25–1.26 Å: no separation at all.

That second measure pointed at XR 163 and 201, and the paired test shows why it was wrong:
model and crystal agree to 0.3 Å at both. What differs there is residue identity — **TRP in
11 of 20 openers at XR 163, where all eight crystals carry PHE or TYR**, and a real side
chain at XR 201 where the crystals have GLY ×5 / ALA ×2 / THR. That is a property of these
sequences rather than a modelling artifact, so it belongs in the fenestration measure and
not here; it also does not predict the rigid docking outcome (Mann–Whitney p = 0.65 over
the 20). A position should enter `flex.positions` only on a paired measurement.

Note that a flexible receptor changes what `minimizedAffinity` measures, so affinities
from a flexible run are not directly comparable with the rigid ones the 1.5 kcal/mol
noise floor was measured on.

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

### The shape of the opening, and the map

`fengeom` cuts the fenestration in the plane of the query's own CAs at XR 156/160/204 —
the same frame the channel uses — and traces the outline of the space a 1.2 Å probe
reaches there, with the start of the exit towards the lipid cut away. That outline
becomes 64 points spaced by arc length, and the points are the descriptor.

The map those outlines sit on is **fitted once and bundled**, so two people get the same
picture of the same references rather than one that shifts with whatever was passed in:

| `--base` | fitted on | references |
|---|---|---|
| `af3` (default) | the natural wild-type AlphaFold 3 models | 35 |
| `all` | those plus the experimental entries of the curated table | 48 |

Two bases rather than one because a structure and its own model sit measurably apart
along PC1 — by method more than by antenna, and relaxing both the same way does not
close the gap (PLAN.md §9). `--base inputs` keeps the old exploratory behaviour, a fit
on whatever you pass, and says so. Only PR-XR candidates are placed; `--place-all`
overrides it. A map records the section parameters it was built with and refuses a query
measured under others, because an outline taken with a different probe is not the same
measurement.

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
critical positions, AlphaFold 3 models of every reference, the fenestration
calibration table, the 52 053 atlas clade representatives and the two fitted shape maps. `scripts/build_*.py` and `scripts/measure_*.py` regenerate each of
them; `scripts/exp_*.py` are the experiments PLAN.md cites.

## Development

```sh
pytest -q                     # the suite; -m "not slow" skips the ones that run smina
ruff check opsinfenster tests
```

## Licence

BSD-3-Clause. See [`LICENSE`](LICENSE). Literature behind the reference data and the
thresholds is in [`REFERENCES.md`](REFERENCES.md).
