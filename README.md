# reLocNT

Predict the first residue of the mature protein from a plant precursor already assigned to a plastid or mitochondrion. Each result includes a one-based position, a ranked list of alternatives and the mature sequence.

[Installation](docs/alternative_installation_methods.md) · [Scan edits](docs/scan-edits.md) · [GPU setup](docs/alternative_installation_methods.md#choose-a-device) · [Input and output](docs/usage.md) · [Benchmarks](docs/REPORT.md) · [繁體中文](docs/zh-TW.md)

## Install v0.3.0

For the packaged version, use a fresh Python 3.12 environment with [PyTorch for your device](docs/alternative_installation_methods.md#choose-a-device). The [release wheel](https://github.com/zongyanliu/relocnt/releases/tag/v0.3.0) includes the three linear heads and five cached examples.

```sh
python -m pip install https://github.com/zongyanliu/relocnt/releases/download/v0.3.0/relocnt-0.3.0-py3-none-any.whl
relocnt-selfcheck
relocnt scan-edits --example --out-dir demo --markdown
```

Open `demo/summary.tsv` for wild-type scores or `demo/report.md` for a short report. These examples run offline after installation. To use your own FASTA, install the [encoder extra](docs/alternative_installation_methods.md#wheel).

## Run from source with uv

Use Python 3.12 and [uv](https://docs.astral.sh/uv/getting-started/installation/). Run these commands in a terminal on Linux, macOS or Windows. If you downloaded a source archive, start in the extracted folder and skip the first two lines.

```sh
git clone https://github.com/zongyanliu/relocnt.git
cd relocnt
uv sync --locked
uv run --no-sync relocnt-selfcheck
uv run --no-sync relocnt --example --out example.tsv
```

Installation needs network access. The example uses bundled embeddings and runs on CPU without downloading a language model. The self-check should report `Passed: 5/5`. The first two rows of `example.tsv` give these results.

| Protein | Precursor length | Mature start | Score | Mature length |
|---|---:|---:|---:|---:|
| X1b_mTP_physcomitrium_20f58695 | 502 | 37 | 0.197903 | 466 |
| X1b_cTP_maize_010685cd | 370 | 142 | 0.509508 | 229 |

A start of **37** removes residues 1–36. Scores rank candidate positions within a protein. They cannot establish localization or confirm a cleavage event.

## Predict from FASTA

For CPU inference, add the encoder to the same environment. The first run retrieves ESM-C 600M weights, approximately 2.4 GB. Start with the supplied FASTA, then replace it with your own.

```sh
uv sync --locked --extra embed
uv run --no-sync relocnt --devices
uv run --no-sync relocnt example/plant_example.fasta --device cpu --out sites.tsv --mature-fasta mature.fasta
```

Use a new output filename for each run. For larger inputs use `--batch-size 4` and increase it if memory permits. The program streams records in input order. It accepts plain or gzipped FASTA.

**Using a GPU?** Follow the [accelerator installation steps](docs/alternative_installation_methods.md#choose-a-device) in a separate environment. The locked uv setup selects CPU wheels on Linux and Windows. After installing the matching PyTorch build, run the following commands in the activated environment.

```sh
relocnt --devices
relocnt precursors.fasta --device auto --batch-size 4 --out sites.tsv
```

## Review mature starts and single substitutions

With the encoder installed, run `relocnt scan-edits` on independently localized precursors. In a uv checkout, prefix each command with `uv run --no-sync` after installing the embed extra.

```sh
relocnt scan-edits precursors.fasta --summary-only --out-dir wild-types
relocnt scan-edits precursors.fasta --mode construct --out-dir edits --markdown
```

Use `summary.tsv` to rank exact starts by `wt_top1_score`. To rank calls within **±2 residues**, use `pm2_mass`, the summed score at the peak and up to two valid candidates on each side. A high local sum with a modest peak means several nearby positions share the score. Both scores are uncalibrated.

| Mode | Single substitutions per precursor | Maximum in the default window |
|---|---|---:|
| `construct` (default) | A, S, V, G or T at P1′ and existing Arg to Ala at P2 or P3 | 7 |
| `ala` | Each non-alanine residue to alanine | 9 |
| `sat` | Each standard residue to its 19 alternatives | 171 |

The default `--window -5:3` covers P5 through P4′, with the predicted mature start at offset 0. Each substitution requires a new encoder pass without retraining. The default limit is **50 selected sequences**. Use `--ids` to select FASTA identifiers. The `--summary-only` option skips all substitutions.

Check `mutants.tsv` for changes at the original site and shifts in the predicted peak. N-degron flags describe sequence groups. Neither those flags nor edit tags such as `STABILIZING_SAFE` predict in vivo stability, half-life or import efficiency. See [scan settings and output definitions](docs/scan-edits.md).

## Choose a workflow

| Goal | Start here |
|---|---|
| Install with pip, Conda, a local wheel or Docker | [Installation options](docs/alternative_installation_methods.md) |
| Use cached HDF5 features or a local encoder | [Offline prediction](docs/usage.md#cached-features) |
| Select a particular GPU or diagnose a missing device | [Device selection](docs/alternative_installation_methods.md#choose-a-device) |
| Interpret positions or handle short proteins | [Output columns](docs/usage.md#output) |
| Check the reported results | [Evaluation panels](docs/REPORT.md) and [analysis scripts](docs/pipeline_notes.md) |

## Model and scope

A width-15 linear convolution scores frozen ESM-C 600M residue features. Each of three heads has 17,280 weights. reLocNT averages their position distributions and returns the highest-scoring site. The encoder sees up to 1,022 residues. Candidate starts span positions 2 through 200 or the precursor end, whichever comes first.

Every valid input receives a site, even a protein outside the intended compartments. Filter for localization first. On the 166-protein primary panel, the supplied head recovered **85 exact starts** and **127 within two residues**. Of those proteins, 150 were plastid precursors. The [expanded evaluation](docs/REPORT.md) used a separate fit.

[Model settings](release/model.json) · [Source license](LICENSE) · [ESM-C 600M](https://huggingface.co/biohub/ESMC-600M)
