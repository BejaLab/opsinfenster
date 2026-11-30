# AlphaFold 3 models (`opsinfenster/data/af3/`)

Structures for the reference collection members that have no experimental structure, and
for the calibration set of non-fenestrated rhodopsins and their opened variants.

## Inputs

| File | Records | What |
|---|---|---|
| `antenna_binders.fasta` | 5 | characterized antenna binders with no PDB entry; all G at BR 138 (= XR 156) |
| `nonfenestrated_wt.fasta` | 16 | characterized, non-fenestrated PRs and XRs (W or F at BR 138) |
| `nonfenestrated_opened.fasta` | 16 | the same 16 with the single substitution W/F156→G |
| `nonfenestrated_double.fasta` | 20 | the opened variants with the XR 160 position changed as well |
| `references.fasta` | 20 | the rest of the reference collection, so every reference has a model |
| `crystal_constructs.fasta` | 2 | GPR and BPR as the exact chains of 8CQC and 4KNF |

Built by `scripts/build_binder_targets.py`, `scripts/build_negative_variants.py` and
`scripts/build_double_openers.py` from the Rhodopsin Atlas; every substitution is verified
against the source sequence before writing.

## Everything is modelled, including proteins that have structures

The measurement this project makes is a **difference** — fenestration geometry and docking
score of a wild type against its own opened variant — and a difference between an
experimental structure and a predicted one confounds the substitution with the method. The
opened variants can only be models, since they do not exist, so their wild-type partners
are models too, from the same MSA, templates, sampling and ranking. Experimental
structures are still used, separately, to check the models against; they do not enter the
paired comparison.

## How they were produced

AlphaFold 3 3.0.4, through [`run_alphafold3`](https://github.com/BejaLab/run_alphafold3),
with a rhodopsin-specific data directory rather than the general databases:

| | |
|---|---|
| MSA database | Rhodopsin Atlas full-length 90 % clusters, 367 815 sequences (snapshot 2026-09-10), in place of AF3's MGnify clusters. A non-rhodopsin chain gets no MSA here |
| Templates | 616 mmCIF entries — every PDB structure containing `RET` or `LYR` |
| Sampling | 10 seeds × 5 diffusion samples = **50 models per query**; 10 recycles |
| Model chosen | highest `ranking_score` (AF3's own); a model with a clash is never chosen over one without |
| Modifications | the retinal-binding lysine is written as `LYR`; verified present, exactly one per model |

50 models rather than the usual 25 because the signal is a small, local change in a
side-chain-sized cavity: the per-query sampling spread is of the same order, and is itself
measured (`ensemble_spread*.tsv`). Single-chain predictions, so `ptm` and `ranking_score`
are the quantities to judge by, not `iptm`.

Across every query: `ptm` 0.82–0.96, `ranking_score` 0.90–0.96, no clashes anywhere, MSA
depth ~4 700–5 000, 4 templates per chain. Each model's sequence and its residue at BR 138
were verified with `gemmi` after the fact rather than assumed.

The AlphaFold 3 environment record for these runs — version and commit, weights
checksum, model flags, JAX and driver — and the script that assembles the data directory
above are kept with the project's working notes rather than in the package. The search
databases are as much a part of a prediction as the weights, so both are recorded.

## What is here

`report.tsv` per run (best sample, `ranking_score`, `ptm`, `fraction_disordered`,
`has_clash`, modifications, template and MSA counts), and `best/<query>_best/` holding the
chosen model (`query_model.cif`, pLDDT in the B-factor column) with its
`query_summary_confidences.json`.

Not here, and git-ignored: the job JSONs carrying the MSAs and templates, the PAE files
(pLDDT is already in the model's B-factor column), and the other 49 models per query.
