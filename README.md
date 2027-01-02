# reLocNT

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zongyanliu/relocnt/blob/main/notebooks/reLocNT_Colab.ipynb)
[![Release](https://img.shields.io/github/v/release/zongyanliu/relocnt)](https://github.com/zongyanliu/relocnt/releases/tag/v0.3.0)

**Coordinate-audited prediction of plant organellar mature N-termini by minimal linear decoding of frozen protein language models.**

`reLocNT` predicts the **one-based first mature residue** (and outputs the implied mature protein sequence) for plant chloroplast (cTP) and mitochondrial (mTP) precursors using a frozen **ESM-C 600M** encoder and a **17,280-weight** width-15 linear convolution (averaged across three seeds).

---

## Google Colab

[Open reLocNT in Google Colab](https://colab.research.google.com/github/zongyanliu/relocnt/blob/main/notebooks/reLocNT_Colab.ipynb). Run the three steps in order. You can use the notebook directly without saving a copy to Google Drive.

**Before you run** &nbsp; Colab may ask whether you trust this notebook because it comes from GitHub. Use **Show code** to review each step. reLocNT processes your input in the Colab runtime and does not require you to mount Google Drive or provide an API key.

1. **Choose your input.** Run Step 1 and click **Choose Files** to upload a FASTA file. To paste a protein or try the tomato, moss and maize examples, change **Source** to **Paste sequence** or **Examples (all three)** before running Step 1.
2. **Choose analyses.** Keep **Predict_mature_start** for a quick prediction, check several analyses, or check **Run_all_analyses** to run all five at once. Leave **Protein_IDs** blank to include every sequence, then run Step 2.
3. **Download the results.** Run Step 3 to get one ZIP with a combined CSV, mature sequences, plots and a folder of detailed tables for each analysis. You can also download just the CSV or mature FASTA.

The default prediction switches to batch mode above 50 proteins. Any selection that includes a substitution scan, including **Run_all_analyses**, accepts up to 50 proteins. To try all five analyses on a large file, enter a few comma-separated IDs from Step 1.

The first prediction in a new runtime downloads the ESM-C model (about 2.4 GB), including when you use the examples. A GPU is optional and helps most with the saturation scan.

Only upload sequences you can process on a hosted runtime. To keep your data on your own computer, use the local installation below.

## Quick start on a computer or server

**No GPU is required.** Use a fresh 64-bit Python 3.12 environment. [Installation options](docs/alternative_installation_methods.md) cover pip, uv, Conda, Micromamba, Docker and local wheels. See also the [繁體中文指南](docs/zh-TW.md).

For a CPU-only install on Linux or Windows, install CPU PyTorch first. This avoids unnecessary NVIDIA downloads. On macOS, use `python -m pip install torch` instead. If you already have compatible PyTorch or plan to use a [GPU build](docs/alternative_installation_methods.md#choose-a-device), skip this step.

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### Option A · Predict your own FASTA

Install the [v0.3.0 wheel](https://github.com/zongyanliu/relocnt/releases/tag/v0.3.0) with the encoder extra. This works without Git.

```bash
python -m pip install "relocnt[embed] @ https://github.com/zongyanliu/relocnt/releases/download/v0.3.0/relocnt-0.3.0-py3-none-any.whl"
relocnt-selfcheck
relocnt predict my_proteins.fasta --device cpu --out preds.tsv
```

The first FASTA prediction downloads about 2.4 GB of ESM-C 600M weights unless they are already cached. Replace `my_proteins.fasta` with your own precursors. The TSV includes `mature_start`, `score` and `mature_sequence`. Use a new output path for every run.

For installations from the tagged Git source, substitute `python -m pip install "relocnt[embed] @ git+https://github.com/zongyanliu/relocnt.git@v0.3.0"` for the first command above.

For larger inputs on NVIDIA hardware, use CUDA-enabled PyTorch and a larger batch.

```bash
relocnt --devices
relocnt predict my_proteins.fasta --device cuda --batch-size 4 --out preds_gpu.tsv
```

### Option B · Try five proteins offline

The base wheel needs PyTorch, NumPy and h5py. The example uses bundled embeddings and runs offline after installation without downloading the ESM-C model.

```bash
python -m pip install https://github.com/zongyanliu/relocnt/releases/download/v0.3.0/relocnt-0.3.0-py3-none-any.whl
relocnt-selfcheck
relocnt scan-edits --example --out-dir demo --markdown
```

Expect `Passed: 5/5`. Open `demo/summary.tsv` or `demo/report.md`. For new sequences and substitutions, install the encoder extra from Option A.

---

## New in v0.3.0: `pm2_mass` & `scan-edits`

`reLocNT v0.3.0` retains the exact same frozen encoder, linear weights, and byte-identical `predict` / `selfcheck` outputs as `v0.2.0`, while adding the zero-retraining `scan-edits` subcommand:

### 1. Fast triage & local-region confidence (`--summary-only`)

On the 388-protein benchmark with a separate fit, the top-1 score better ranks exact single-residue hits (AUROC **0.708** vs. 0.654), whereas summing softmax probability within ±2 residues of the top call (`pm2_mass`) raises ±2-aa region reliability AUROC from **0.685 to 0.767** (+0.083, 95% CI +0.041 to +0.126).

```bash
# Compute top-1, pm2_mass, entropy, triage bands, and N-degron shift flags (skips mutagenesis)
relocnt scan-edits my_proteins.fasta --summary-only --out-dir results
```

### 2. Local-window mutagenesis for construct review (`P5–P4′`)

The default window spans `-5` to `+3` (P5–P4′). Replace `PROTEIN_ID` with the first word of a FASTA header. All `scan-edits` modes, including `--summary-only`, accept at most 50 selected sequences by default. For larger sets, use `predict` or select a subset with `--ids`. See the [scan guide](docs/scan-edits.md) for limits and output definitions.

```bash
# Construct review (up to 7 targeted substitutions per protein)
relocnt scan-edits my_proteins.fasta --ids PROTEIN_ID --mode construct --out-dir construct_out --markdown

# Alanine scan across the 9-residue window (up to 9 substitutions)
relocnt scan-edits my_proteins.fasta --ids PROTEIN_ID --mode ala --out-dir ala_out --markdown

# Full saturation mutagenesis across the window (up to 171 substitutions, GPU recommended)
relocnt scan-edits my_proteins.fasta --ids PROTEIN_ID --mode sat --device auto --out-dir sat_out --markdown
```

Each output directory contains these files.
- `summary.tsv`: Wild-type `wt_top1_pos`, `wt_top1_score`, `triage_band`, `pm2_mass`, `site_entropy`, Rule A/B N-degron classes, `±1` shift-flip risk, and top candidate edits.
- `mutants.tsv`: Per-mutant site predictions, score deltas, shift status, and `edit_tag` (`STABILIZING_SAFE`, `SHARPENING`, `DISRUPTIVE`, `NEUTRAL`).
- `report.md` (with `--markdown`): Human-readable construct review summary.

---

## Interpreting Scores & Recommended Workflow

1. **Establish organellar targeting independently** (e.g., via [DeepLoc 2.1](https://services.healthtech.dtu.dk/services/DeepLoc-2.1/) or experimental evidence). `reLocNT` has **no abstention class** and returns a start position from residue 2 through the shorter of residue 200 and the precursor end.
2. **Rank exact calls by the peak score and nearby calls by `pm2_mass`.** Both scores are uncalibrated. Only the peak score (`wt_top1_score` in the scan summary, `score` in predictions) determines the triage band.
   - **`> 0.6` (`HIGH`)**: Check for localization conflicts even with a high score.
   - **`0.2–0.6` (`AMBIGUOUS_PM2`)**: Inspect both leading positions and `pm2_mass`. In this band, 68/80 primary and 179/219 expanded-panel calls fell within two residues.
   - **`< 0.2` (`MANUAL_REVIEW`)**: Low confidence; manual inspection is advised.
3. **Scope boundaries**:
   - Primary evaluation scope is **plant organellar precursors** (predominantly plastid cTPs) with mature starts within residues `2–200`.
   - `scan-edits` reports model-based sequence sensitivity and Rule A/B N-degron classifications; it does **not** predict *in vivo* protein stability or half-life.

---

## Citation

If you use `reLocNT` in your research, please cite:

> Liu Z-Y, Buckler ES. Coordinate-audited prediction of plant organellar mature N-termini by minimal linear decoding of frozen protein language models. *ISMB/ECCB 2027 Proceedings* (*Bioinformatics*), 2027.
