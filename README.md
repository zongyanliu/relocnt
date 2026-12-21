# ntermset

Calibrated candidate sets for the mature N-termini of plant organellar proteins.

Given a plant plastid- or mitochondrion-targeted protein, `ntermset` returns a set of
candidate mature N-terminal positions rather than a single position, with a coverage
level fixed before release. At a nominal 80 per cent the set holds about five positions.

A set is the right output because the truth is a set. Where two experimental references
exist for the same protein they differ by more than four residues in 125 of 498 proteins,
so no single predicted position can agree with both; and 97 of 340 plastid and 288 of 525
mitochondrial proteins carry more than one supported start.

## Scope

The released thresholds were calibrated on six plant organellar benchmarks. **The tool is
for plant proteins.** Applied to metazoan proteins the same construction over-covers with
sets one to two orders of magnitude wider, and for fungi it could not be calibrated at
all, because group-conditional calibration needs at least two benchmarks in a kingdom.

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
ntermset proteins.fasta --out sets.tsv --level 80
```

`--level` takes 80 or 90. With `--embeddings` the language model is skipped and per-residue
ESM-C 600M embeddings are read from an HDF5 file keyed by record name. The module form
`python -m ntermset.predict` works the same way.

To confirm the release reproduces, on CPU, with no model download:

```bash
ntermset-selfcheck
```

It rescores five bundled proteins from their bundled embeddings, checks the candidate sets
against `example/expected_sets_80.tsv` and `example/expected_sets_90.tsv`, and reports how
many have their observed start inside the set. Three of five at nominal 80 per cent and
four of five at nominal 90 per cent is what the shipped release produces; five proteins
say nothing about the method's coverage, for which see the figures below.

## How the sets are built

A frozen ESM-C 600M encoder gives per-residue features, a small convolutional head gives
one sigmoid per residue, and the three released seeds are averaged. A position enters the
set when one minus that posterior falls at or below a threshold. The threshold is an
empirical split-conformal quantile of the same score on the calibration benchmarks, with
the finite-sample correction, so the guarantee is marginal over proteins from that
population and not conditional on any one protein.

Training used the project's weak and strong label pool with every protein homologous to
any calibration benchmark removed, 4,141 of 4,548. Benchmark proteins were never trained
on. `release/thresholds.json` records the thresholds, the calibration benchmarks, the
training counts and the hyperparameters.

## Measured behaviour

Leave-one-benchmark-out over the plant benchmarks, calibrating on the others and scoring
the held-out one, families disjoint between calibration and test:

| nominal | proteins | coverage | median set |
| --- | --- | --- | --- |
| 80% | 642 | 0.8006 | 5 |
| 90% | 642 | 0.9003 | 17 |

Taking the worst of the three seeds in every fold still gives 0.7937 at nominal 80 per
cent with a median set of five. Across the 665 calibration proteins 13, or 2.0 per cent,
receive an empty set at nominal 80 per cent; an empty set is a legitimate conformal
output and is reported as `n_candidates` 0 rather than silently filled.

The deployed head trains on the union-removed pool, so it is no sharper than any
leave-one-out fold, its threshold no smaller, and its realised coverage at or above these
figures.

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
| `ntermset/` | the tool: model, prediction CLI and offline self-check |
| `pyproject.toml`, `environment.yml`, `Dockerfile` | the install routes |
| `scripts/install_release.sh` | wheel installer used by the recommended route |
| `docs/alternative_installation_methods.md` | pip, conda, Docker, Apptainer, batch systems |
| `release/` | the three released heads and the frozen thresholds |
| `example/` | five plant proteins, their embeddings and the expected output |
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
