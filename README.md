# reLocNT

Recovery of mature N-termini for plant organellar proteins.

Given a plant plastid- or mitochondrion-targeted precursor, `reLocNT` reports where the
transit peptide ends: the predicted mature first residue, a short ranked list of
alternatives, and **the mature sequence itself**, so the output can be pasted into a
construct without counting residues by hand.

The head is a single linear convolution over frozen ESM-C 600M features — 17,280 weights,
no bias, no nonlinearity. On plant proteins with every homologue of the training pool
removed it recovers the exact mature start more often than purpose-built predictors; see
*Measured behaviour*.

## Scope

**The tool is for plant proteins whose compartment is already known.** It is not a
localization predictor: give it a cytosolic protein and it will still return a position.
Candidate positions run from 2 to 200, so a precursor whose mature start lies beyond
residue 200 cannot be predicted correctly by construction. The reported score ranks
positions and is **not** a calibrated probability that the position is right.

## Install

Scoring runs on CPU and needs no GPU. The recommended route uses
[uv](https://docs.astral.sh/uv/) and the wheel from the matching release; for pip, conda,
Docker, Apptainer and batch systems see
[docs/alternative_installation_methods.md](docs/alternative_installation_methods.md).

```bash
git clone https://github.com/zongyanliu/ntermset.git
cd ntermset

uv venv
source .venv/bin/activate
bash scripts/install_release.sh
```

Or from source:

```bash
uv sync --extra embed
source .venv/bin/activate
```

The `embed` extra pulls in `esm` and downloads the ESM-C 600M weights, about 2.4 GB, on
first use. It is needed only to embed sequences here. Scoring from precomputed embeddings,
and the self-check, need just `numpy`, `h5py` and `torch`, so a reviewer can confirm the
release without it.

## Using the tool

```bash
ntermset precursors.fasta --out positions.tsv --mature-fasta mature.fasta
```

`positions.tsv` carries one row per protein: `mature_start`, its `score`, the next-best
`alternatives` with their scores, and `mature_sequence`. `--mature-fasta` writes the same
mature sequences as FASTA. `--top` sets how many positions to report, five by default.
With `--embeddings` the language model is skipped and per-residue ESM-C 600M embeddings are
read from an HDF5 file keyed by record name. The module form `python -m ntermset.predict`
works the same way.

To confirm the release reproduces, on CPU, with no model download:

```bash
ntermset-selfcheck
```

It rescores five bundled proteins from their bundled embeddings and checks them against
`example/expected_predictions.tsv`. The examples are X1b evaluation sequences, held out of
this head's training and validation split. Three of the five have their observed start
inside the top five; one is a single residue off and one fails outright. That spread is
deliberate — an example made only of successes would misrepresent the tool, and five
proteins say nothing about accuracy, for which see below.

## How it works

A frozen ESM-C 600M encoder gives per-residue features. One linear convolution of width 15
scores every candidate position, a softmax across positions turns the scores into a ranking,
and the three released seeds are averaged. There is no bias term, no nonlinearity and no
task-specific architecture.

Coordinates matter here and are easy to get wrong: the array index `j` denotes mature first
residue `j + 1`. The per-residue cleavage head released earlier scored the *last residue of
the transit peptide* instead, mapping `j` to `j + 2`. The two conventions are one residue
apart; the published benchmarks mix them, and a blanket conversion corrupts about a third of
the rows. `release/model.json` records the convention, the training split, the seeds and the
hyperparameters.

## Measured behaviour

On 211 plant organellar proteins from the X1b panel, after excluding every sequence
homologous to this head's training pool. A tool that reports no position for a protein is
charged a miss; the `reported` column says how often each one answered at all.

| predictor | exact | within ±2 | reported |
| --- | --- | --- | --- |
| **this release, linear readout** | **105** | **166** | 211 |
| convolutional recurrent decoder, same features | 107 | 168 | 211 |
| DeepMaT, native output | 75 | 140 | 173 |
| TargetP 2.0 | 67 | 108 | 155 |
| per-residue cleavage head released earlier | 75 | 157 | 211 |

Charging a miss for silence could flatter us, so the comparison is repeated on the proteins
each tool actually answers, paired protein by protein, with 10,000 family-clustered resamples:

| restricted to | n | this release | comparator | difference, percentage points |
| --- | --- | --- | --- | --- |
| DeepMaT answered, exact | 173 | 94 | 75 | +10.98 [3.57, 18.56] |
| DeepMaT answered, ±2 | 173 | 149 | 140 | +5.20 [0.58, 10.33] |
| TargetP answered, exact | 155 | 85 | 67 | +11.61 [3.82, 19.50] |
| TargetP answered, ±2 | 155 | 135 | 108 | +17.42 [10.90, 24.50] |

The lead survives on the same proteins, at both tolerances, with every interval excluding
zero. Comparing each tool's rate on its own answered subset would be misleading in the other
direction: DeepMaT reaches 80.9 per cent within ±2 on the 173 it answers, but on those same
173 this release reaches 86.1 per cent, because the proteins a tool declines are the harder
ones. The same-feature deep decoder stays a wash whichever subset is used, which is the point
of shipping the linear one.

Third-party tools may have training overlap with these reference sites, and exposure of the
language model during pretraining cannot be excluded.

## What runs without the research environment

`benchmark/` is self-contained. It needs Python 3.9 or newer and only the standard
library. No network access, GPU or model download is required.

```bash
cd benchmark
python3 -B score.py --check
python3 -B score.py
python3 -B bounds.py
```

`score.py --check` verifies boundaries, missing calls, counts, panel separation and the
paired differences. `score.py` and `bounds.py` print `counts.tsv` and `bounds.tsv`, which
are included so the printed output can be compared against them.

These scripts score predictions that were already made. They do not retrain models, parse
mass spectra, or establish the biological validity of the reference sites.

`benchmark/README.md` documents every column and the rules for scoring an additional tool.

## What needs the research environment

`pipeline/` holds the scripts that produced the tables: panel construction, out-of-fold
prediction, homology filtering, the diagnostic re-decoding of a published model, figures
and release packaging. They read the project's embedding stores and label tables, which
are not redistributed here, and some require a GPU. `pipeline/upstream/` holds the three
training modules they import.

Two environment variables replace paths that were previously hard-coded:

| variable | use | default |
| --- | --- | --- |
| `RELOC_REPO` | root of the research repository | `.` |
| `DIAMOND` | DIAMOND executable | `diamond` |
| `MMSEQS` | MMseqs2 executable | `mmseqs` |

## Contents

| path | contents |
| --- | --- |
| `ntermset/` | the tool: linear readout, prediction CLI and offline self-check |
| `pyproject.toml`, `environment.yml`, `Dockerfile` | the install routes |
| `scripts/install_release.sh` | wheel installer used by the recommended route |
| `docs/alternative_installation_methods.md` | pip, conda, Docker, Apptainer, batch systems |
| `release/` | the released linear readout and its provenance |
| `example/` | five held-out plant proteins, their embeddings and the expected output |
| `benchmark/` | de-identified position tables and the standard-library scorer |
| `pipeline/` | the scripts that produced the tables |
| `docs/REPORT.md` | the full internal report, including analyses not in the manuscript |
| `docs/design.md`, `docs/crossval.md`, `docs/reference_plan.md` | the order in which the analyses were run |
| `docs/pipeline_notes.md` | notes on running the pipeline scripts |

## Provenance of the tables

`paired.tsv` holds 498 distinct sequences in 400 families. `external.tsv` holds 865
sequences in 690 families with no sequence shared with `paired.tsv`. `extra_sites.tsv`
lists every accepted start on each external protein. Proteins are identified by a
truncated sequence digest and families by a hash, so no sequences are redistributed.

The two internal predictors are evaluated out of fold: each sequence and its whole family
were held out of both fitting and validation for the prediction scored here. The
third-party tools may have training overlap with the reference sites, and this is stated
wherever their numbers appear.

## Status of the analyses

The two primary endpoints of the earlier external comparison were fixed before the
external labels were obtained. The paired-reference analysis, the linear readout, the
diagnostic re-decoding and the bounds over admissible starts are retrospective: they were
designed after those results were seen. `docs/REPORT.md` marks which is which. No
third-party held-out test set was used.

## Not included

Third-party model weights, raw mass spectra, protein sequences, the embedding stores and
the label tables. `docs/REPORT.md` names the public accessions each panel was built from.

## License

MIT, see `LICENSE`.
