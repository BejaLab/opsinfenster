# opsinfenster

Does your rhodopsin have the potential to bind a carotenoid antenna?

`opsinfenster` takes rhodopsin structures — experimental or predicted — and assesses
each one for its potential to bind a carotenoid antenna the way PR-XR-clade rhodopsins
do. It measures the **fenestration**, the lipid-facing opening at XR 156 (= BR 138)
through which the antenna reaches the retinal pocket; it then docks a panel of
carotenoids and reports which of the two known binding **orientations** the groove can
adopt, and how well each one scores.

## Status

| | |
|---|---|
| `opsinfenster check` | **works** — TM completeness, fenestration, XR 156, XR 160, the retinal lysine, the PR-XR clade and candidacy call, the gate, fenestration snapshots, and the cross-section of every structure's opening |
| `opsinfenster dock` | **works** — ensembles, smina, orientation classes, per-class report |
| `opsinfenster run` | **works** — check, gate, then dock whatever passed |
| `opsinfenster doctor` | **works** — which external tools were found and what each enables |
| `opsinfenster fengeom` | **works** — the cross-section of each fenestration, its area and outline, and where it sits on a bundled reference map |
| clade call | **works** — DIAMOND against 89 269 atlas representatives from the reference data (`fetch-data`); no network at run time, no database |
| TM3 motif, critical positions | not implemented |
| retinal pocket detection | not implemented |
| `calibrate`, `build-refs`, `report.xlsx` | not implemented |

Commands that are not implemented say so and exit 3; they never pretend to have run.
`check` and `run` print what they did **not** check, for the same reason.

One structure that cannot be processed does not stop the others. What fails at a
per-structure stage is listed in `errors.tsv` and left out of the stages after it;
everything else is written as usual, and the command exits 1 at the end. What concerns
the whole batch — a missing tool, the DIAMOND search, the conformer ensembles, a refused
`--resume` — still stops the run at once.

## Install

One conda env, plus one script that adds smina to it:

```sh
conda env create -f environment.yaml -p ./env      # or -n opsinfenster for a shared install
conda activate ./env
pip install -e .                                   # `pip install .` for a shared install
scripts/install_smina.sh                           # into the active env; or pass its prefix
opsinfenster fetch-data                            # the large reference data, ~13 MB, once
opsinfenster doctor
```

`fetch-data` downloads the reference data that are too large for the package (see
[Reference data](#reference-data)) from this repository's release, checks the sha256
the package pins, and unpacks them into `<env>/share/opsinfenster/<tag>/`. On a machine
without internet, download the tarball elsewhere and pass it with `--from`.

smina cannot be solved into the env itself: it is built against a 2023 boost and would
drag the whole stack back with it (see the note in `environment-smina.yaml`). The script
gives it a prefix of its own nested at `<env>/opt/smina` and puts `smina` and `obabel`
launchers in `<env>/bin`. Removing the env removes smina; re-running the script refreshes
it. It takes about a minute, once.

`doctor` prints every external program it found, its version and where it came from, and
says what a missing one disables:

| program | needed for |
|---|---|
| **USalign** | superposition into the XR frame; everything else depends on it |
| **smina** | docking |
| **obabel** | the rigid-chain ligand PDBQT (ships inside smina's prefix) |
| diamond | the PR-XR clade call, and the reference labels on the shape map |
| PyMOL | fenestration snapshots (skipped with a note when missing) |
| fpocket | pocket detection (not implemented) |

`check` needs US-align alone, so it runs on a machine with no docking software at all.

**The first clade call is slower.** The atlas representatives ship as a gzipped FASTA;
the DIAMOND databases built from them go to a cache (`$OPSINFENSTER_CACHE`, else
`$XDG_CACHE_HOME/opsinfenster`) on first use, keyed by the content of the set and the
DIAMOND version, and every later run reuses them. Nothing is fetched at run time, and
the atlas is not contacted.

## Quick start

```sh
# the whole thing: check, gate, dock what passed
opsinfenster run my_model.cif -o out -j 8

# checks only -- fast, no docking, says what the gate would decide
opsinfenster check *.cif -o out

# many models: 8 at a time, each in its own process (docking: 8 x 4 cores in all)
opsinfenster run *.cif -o out -w 8 -j 4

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
| `checks.tsv` | query | chain, TM-score and RMSD to the frame, retinal, per-TM completeness and CA RMSD, the fenestration (`open` or `shut`; its clearance, where it is narrowest and the atom there, for an open one whether it keeps a protein rim, for a shut one the residues that block it; the plane residues), the route bottleneck and its residue, XR 156, XR 160, the retinal lysine, the gate decision, flags |
| `snapshots/<query>_face.png`, `_section.png` | query | the whole protein from the lipid side, with the frame's antenna drawn as a yardstick, and in cross-section through the fenestration's narrowest point: opaque hydrophobicity-coloured surface, with the retinal (sticks) showing where the section cuts (a cartoon too when `snapshot.surface_transparency` is above 0); same camera and scale for every query; `views.json` holds the cameras and each section's cut depth. `--without-antenna` also writes `<query>_face_noantenna.png` |
| `calls.tsv` | query | whether it was docked and why not, the plausible classes, the leader, the margin, whether they are separated, the fenestration and its clearance, the route bottleneck |
| `classes.tsv` | query × orientation class | pose count, best affinity and RMSD, which reference it matched, the gap to the leader |
| `poses.tsv.gz` | pose | every pose with its class assignment and distances to every reference |
| `sections.tsv`, `outlines.tsv`, `sections.png` | query | the cross-section of the opening in the structure's own CA plane: status, area, what was cut as the exit, and the outline itself. Measured whatever the gate decides |
| `errors.tsv` | failure (only when something failed) | the query, its input path, the stage it failed at, and the message |
| `scores.tsv`, `axes.tsv`, `nearest.tsv`, `shape_map.png` | reference and query (`fengeom`) | where each structure sits on the reference map, the variance each axis explains, and each query's nearest references |

plus `receptors/`, `conformers/`, `docking/` and a `run.json` recording the parameters
the directory was built with. Nothing is reused silently: a rerun regenerates everything
unless `--resume`, and a resume into a directory built with other parameters is refused.

## How it decides

### The fenestration, and the gate

**The fenestration's clearance** (`opsinfenster/fenestration.py`, what the gate reads).
The CAs of the query's residues at XR 156, 160 and 204 define a plane, in the query's own
coordinates. A probe passes when it crosses the wall from 0.5 Å inside that plane to
2.5 Å outside it, near the axis and enclosed by protein on its pocket side, and from
there reaches the lipid. The clearance is the widest probe that passes, scanned in
0.01 Å steps, and the fenestration is `open` when it reaches the cutoff, 1.55 Å. The
clearance is a width, not a verdict: the wall is never packed tight, so a shut
fenestration usually still passes a probe smaller than a water molecule, and only some
pass none at all (the clearance is then empty). Over the 66 structures whose answer is
known, the 21 known binders measure 1.80–2.25 Å, while no known closed structure
reaches more than 1.30 Å. Past 1.0 Å an open fenestration may lose its protein rim and
run into the groove along TM5 instead of leaving the wall through a single hole
(`fenestration_rimmed` is then false; it is left empty for a shut one); requiring
enclosure all the way through used to read such openings as shut. The superposition only has to say which residues are XR 156, 160 and
204, so the measure does not depend on how close the query is to XR; a frame whose CAs
sit unusually far apart (XR 156–204 or 160–204 outside 6.5–9.0 Å) is flagged as
distorted.

**Is XR 156 where the superposition puts it?** A fragment of two or three helices can be
superposed a whole helix away, so the placement is checked twice before anything is read
through it. The residue pairs over TM4–TM6 must score above a BLOSUM62 floor, which a
slid register does not reach. And the clade call's alignment to the nearest atlas
representative, whose own BR 138 is known, places XR 156 from the sequence; it is read
over two helical turns, since a pairwise alignment is not to be trusted at one residue,
and the structural XR 156 must lie within 5 residues of that span. This is a check
against a helix-scale slide, not a second placement. When either check refuses it, the
fenestration is not measured, and everything else read through the alignment is left
empty: the residues at XR 156, 160 and 240, the TM completeness, the per-helix RMSDs and
the route bottleneck. `placement` in `checks.tsv` says which check refused it, and
`placement_why` why.

**What blocks a shut fenestration** (`fenestration_blockers`). Each residue lining the opening is
truncated in turn by deleting side-chain atoms — XR 156 to G when it is not G or A,
everything else to A, prolines only at XR 156 — and the
clearance measured again; the residues whose truncation opens it at the cutoff are listed,
the widest opening first, or `complex` when none does. It names what shuts the opening
in that structure, not a substitution predicted to open the protein (side chains are not
repacked).

**The route bottleneck** (`opsinfenster/route.py`, reported alongside; the gate
reads it with `gate.fenestration_measure: route`). Every reference antenna traces a route
through the groove, fixed in the XR frame, so the routes are identical for every query
and only the query's atoms change. The bottleneck is the widest probe that still passes
within 9 Å of XR 156 — the opening itself, not the whole groove. On the same structures
(`opsinfenster/data/fenestration_calibration.tsv`): crystal complexes holding an antenna
1.59–2.41 Å, models of known binders 1.16–1.95 Å, known closed −0.88–0.03 Å. Its cutoff,
1.0 Å, sits in that gap. The measure responds to the one substitution that opens the
groove in **19 of 19** wild-type/opener pairs, and the closing control reverses it.

The **gate** is the only thing here that stops work rather than annotating it, so it is
deliberately narrow — three conditions skip docking:

- no fenestration;
- TM5 incomplete (< 0.85 of the XR span aligned);
- TM6 incomplete.

Everything else — a distant structure, TM5–TM6 far from the frame, a missing retinal
lysine, an odd residue at 156 or 160, an input without retinal, gaps outside TM5/TM6 — is
a **flag**, and the structure is docked anyway. A flag that stopped a run would hide the
cases worth looking at. TM5–TM6 distance from the frame was a fourth condition until it
turned out to measure distance from SrXR, which *is* the frame: it tracked family rather
than readability and rejected proteorhodopsins wholesale, and every structure it rejected
read closed anyway.

### Is it a PR-XR protein at all? The candidacy call

A separate question from the gate, and deliberately not merged with it. A **candidate**
is a protein of the PR-XR clade carrying **G or A at XR 156**:

- **the clade** comes from a DIAMOND search against 89 269 atlas representatives from the
  reference data — the PR-XR-like and the other classes as two databases, one hit each,
  so the best hit on each side always comes back and a near-tie shows. Below 30 % identity
  to everything the answer is *uncertain*, not negative. Identity to the bundled reference
  *structures* cannot do this job: a real clade member has been seen at 28.6 %;
- **G or A at 156**: every one of the twelve known binders carries G there and every known
  non-binder carries W, Y or F. No bundled structure carries A; it is admitted as the only
  other residue small enough to leave the groove open.

It is **not** the gate. A protein that fails candidacy is still docked and still reported
— what candidacy decides is which structures `fengeom` places on the reference map, where
the axes mean nothing for a protein of another kind. The call is three-valued: without
DIAMOND, or with no residue aligned to 156, it is *not determined* rather than "no".

### The second residue of the opening, XR 160

One helical turn along TM5 from the fenestration position. Over the 70 structures measured
it separates the classes completely: the 21 antenna binders carry T (×10), G (×10) or A
(×1), while the 42 opener constructs, non-fenestrated wild types and closed PR crystals
carry M (×32), C (×6) and others. The T/G split is by family — XR-family binders carry T,
every proteorhodopsin antenna binder carries G. It is also what *stops* the openers that
fail: it is named as the route bottleneck residue in 7 of the 9 PR openers that stay shut.

`check` reports it and flags anything outside T/G/A. It **never** gates: a groove that is
open with the wrong residue there is still docked, because the claim is a correlation over
70 structures, not a mechanism that has been tested.

### Docking, and what gets reported

The conjugated chain is docked **rigid**: smina has no torsional potential, so with every
bond free it twists the polyene into conformations that cannot exist (37 % of main-chain
torsions beyond 30° against 6 % in real complexes). The chain therefore goes into a rigid
PDBQT `ROOT` and its conformational freedom comes from docking an **ensemble** instead —
conformers filtered to the shape envelope of the eight real antenna complexes, with a
separate condition between the two extreme chain methyls keeping every main-chain torsion
there at least 90° away from cis. A *cis* bond in that stretch is a different compound or
a kink that breaks the conjugation the chromophore exists for; the ring joints, which
legitimately vary, are outside it. The same condition applies when assigning poses, so a
run already docked can be re-filtered without docking anything again.

**Receptor side chains.** An AlphaFold model is folded *apo*, so nothing holds the groove
open and side chains can relax into it. A side chain is handed to smina as flexible
(`--flexres`, config `flex:`) when it is in TM5 or TM6, has an atom inside the docking box,
and aligns to one of `flex.positions` — 153, 157, 198, chosen on a paired crystal/model
measurement of the same proteins (`scripts/measure_apo_intrusions.py`). The choice is
written to `flexible.tsv` beside the results. Note that a flexible receptor changes what
`minimizedAffinity` measures, so those affinities are not directly comparable with the
rigid ones the noise floor was measured on.

The report then names, per query, **every orientation class the groove reached**, with its
best affinity and the reference it matched, rather than one winner:

- **separated** — the leader clears the noise floor;
- **both plausible, not separated** — gap under `selection.min_margin` (1.5 kcal/mol,
  measured: the *wrong* class has won by as much as 1.49, the right one by as little as
  0.20);
- **only one class reached** — the other was never sampled; nothing was outscored.

On the 12 native protein–antenna pairs this gives 2 separated (both correct), 3
single-class and 7 unseparated. That is a weaker claim than the 10/12 a winner-takes-all
rule reports, and it is the claim the data support. The NQ class also rests on a **single**
reference, 9JOW, so "NQ" currently means "resembles 9JOW" — the per-class table always
names the reference it matched.

### The shape of the opening, and the map

`fengeom` cuts the fenestration in the plane of the query's own CAs at XR 156/160/204 —
the same frame the fenestration's clearance uses — and traces the outline of the space a 1.2 Å probe
reaches there, with the start of the exit towards the lipid cut away. That outline becomes
64 points spaced by arc length, and the points are the descriptor.

The map those outlines sit on is **fitted once and bundled**, so two people get the same
picture of the same references rather than one that shifts with whatever was passed in:

| `--base` | fitted on | references |
|---|---|---|
| `af3` (default) | the natural wild-type AlphaFold 3 models | 35 |
| `all` | those plus the experimental entries of the curated table | 48 |

Two bases rather than one because a structure and its own model sit measurably apart along
PC1 — by method more than by antenna, and relaxing both the same way does not close the
gap. `--base inputs` keeps the exploratory behaviour, a fit on whatever you pass, and says
so. Only PR-XR candidates are placed; `--place-all` overrides it. A map records the section
parameters it was built with and refuses a query measured under others, because an outline
taken with a different probe is not the same measurement.

## Configuration

Everything tunable is in `opsinfenster/default_config.yaml`, with the provenance of each
number in a comment beside it. A user file is merged over it key by key:

```sh
opsinfenster run model.cif -o out -c my.yaml
```

Unknown keys are an error, so a typo cannot silently fall back to a default.

## Reference data

Built once, never fetched at run time, in two parts.

**In git and in the package** (`opsinfenster/data/`): the XR (3DDL) frame with the eight
reference antennas and the shared docking box, the carotenoid panel, the XR
transmembrane spans, the curated reference structures and critical positions, the
fenestration calibration table, the AlphaFold 3 inputs and the two fitted shape maps.

**Attached to the release** (`opsinfenster fetch-data`): the atlas clade
representatives, the best AlphaFold 3 model of every reference and variant, and the
PyMOL session the frame was built from, as `opsinfenster-data-<version>.tar.gz`. They
are too large for git, and the clade set changes with every atlas release.
`opsinfenster/data/release.json` pins the release and the sha256, so a given commit
always gets the same files; a version whose data did not change points at the release
where they last did. A source checkout that holds a file in `opsinfenster/data/` uses it
before the installed copy, so a rebuilt file is picked up at once.

`scripts/build_*.py` and `scripts/measure_*.py` regenerate each of them;
`scripts/exp_*.py` are the experiments behind the thresholds. For a release whose data changed,
`scripts/build_data_release.py` packs them into `dist/` and re-pins `release.json` to that
version; commit the pin with the version, tag it, and attach the tarball to the
release.

## Development

```sh
pytest -q                     # the suite; -m "not slow" skips the ones that run smina
ruff check opsinfenster tests
```

## Licence

BSD-3-Clause. See [`LICENSE`](LICENSE). Literature behind the reference data and the
thresholds is in [`references.bib`](references.bib).
