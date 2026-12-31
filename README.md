# reLocNT

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zongyanliu/relocnt/blob/main/notebooks/reLocNT_Colab.ipynb)
[![Release](https://img.shields.io/github/v/release/zongyanliu/relocnt)](https://github.com/zongyanliu/relocnt/releases/tag/v0.3.0)

**Coordinate-audited prediction of plant organellar mature N-termini by minimal linear decoding of frozen protein language models.**

`reLocNT` predicts the **one-based first mature residue** (and outputs the implied mature protein sequence) for plant chloroplast (cTP) and mitochondrial (mTP) precursors using a frozen **ESM-C 600M** encoder and a **17,280-weight** width-15 linear convolution (averaged across three seeds).

---

## No-Install Option (1-Click Google Colab)

Want to upload a FASTA file without installing Python or PyTorch locally? Click the badge above to open **[`notebooks/reLocNT_Colab.ipynb`](https://colab.research.google.com/github/zongyanliu/relocnt/blob/main/notebooks/reLocNT_Colab.ipynb)** in Google Colab (free T4 GPU supported).

---

## Quick Start (Local / Server)

Choose **Option A** if you want to run `reLocNT` on your own FASTA files (automatically downloads and runs ESM-C 600M), or **Option B** for a lightweight offline test without PyTorch/ESM-C.

### Option A: Run on your own FASTA files (Recommended)

Install `relocnt` with the `[embed]` extra (includes PyTorch + ESM-C 600M support; works on both **NVIDIA GPU** and **CPU**):

```bash
pip install "relocnt[embed] @ git+https://github.com/zongyanliu/relocnt.git@v0.3.0"
```

Verify installation:

```bash
relocnt-selfcheck
```

Predict mature N-termini directly from any FASTA file (streaming inference; ~3.3 GiB host RAM even for a full proteome):

```bash
# GPU (recommended for large FASTA files)
relocnt predict my_proteins.fasta --device cuda --out preds.tsv

# CPU (suitable for small/targeted sets, ~3.3 s per protein)
relocnt predict my_proteins.fasta --device cpu --out preds.tsv
```

### Option B: Lightweight offline self-check & demo (No ESM-C download)

If you only want to verify the packaged weights and inspect example outputs without downloading ESM-C:

```bash
pip install https://github.com/zongyanliu/relocnt/releases/download/v0.3.0/relocnt-0.3.0-py3-none-any.whl
relocnt-selfcheck
relocnt scan-edits --example --out-dir demo --markdown
```

For Conda, Docker, and alternative installation instructions, see [`docs/alternative_installation_methods.md`](docs/alternative_installation_methods.md).

---

## New in v0.3.0: `pm2_mass` & `scan-edits`

`reLocNT v0.3.0` retains the exact same frozen encoder, linear weights, and byte-identical `predict` / `selfcheck` outputs as `v0.2.0`, while adding the zero-retraining `scan-edits` subcommand:

### 1. Fast triage & local-region confidence (`--summary-only`)

On the 388-protein benchmark, the top-1 score better ranks exact single-residue hits (AUROC **0.708** vs. 0.654), whereas summing softmax probability within ±2 residues of the top call (`pm2_mass`) raises ±2-aa region reliability AUROC from **0.685 to 0.767** (+0.083, 95% CI +0.041 to +0.126).

```bash
# Compute top-1, pm2_mass, entropy, triage bands, and N-degron shift flags (skips mutagenesis)
relocnt scan-edits my_proteins.fasta --summary-only --out-dir results
```

### 2. Local-window mutagenesis for construct review (`P5–P4′`)

Scan single-residue substitutions around the predicted cleavage site (default offsets `-5` to `+3`, covering `P5–P4′`, with a default 50-sequence guard):

```bash
# Construct safety check (up to 7 targeted substitutions per protein)
relocnt scan-edits my_proteins.fasta --ids PROTEIN_ID --mode construct --out-dir edits_out --markdown

# Alanine scan across the 9-residue window (9 substitutions)
relocnt scan-edits my_proteins.fasta --ids PROTEIN_ID --mode ala --out-dir edits_out --markdown

# Full saturation mutagenesis across the window (171 substitutions; GPU recommended)
relocnt scan-edits my_proteins.fasta --ids PROTEIN_ID --mode sat --device cuda --out-dir edits_out --markdown
```

Outputs in `--out-dir`:
- `summary.tsv`: Wild-type `top1_pos`, `top1_score`, `triage_band`, `pm2_mass`, `site_entropy`, Rule A/B N-degron classes, `±1` shift-flip risk, and top candidate edits.
- `mutants.tsv`: Per-mutant site predictions, score deltas, shift status, and `edit_tag` (`STABILIZING_SAFE`, `SHARPENING`, `DISRUPTIVE`, `NEUTRAL`).
- `report.md` (with `--markdown`): Human-readable construct review summary.

---

## Interpreting Scores & Recommended Workflow

1. **Establish organellar targeting independently** (e.g., via [DeepLoc 2.1](https://services.healthtech.dtu.dk/services/DeepLoc-2.1/) or experimental evidence). `reLocNT` has **no abstention class** and always returns a start position in residues `2–200`.
2. **Use both `top1_score` and `pm2_mass` as triage/ranking scores** (not calibrated posterior probabilities):
   - **`> 0.6` (`HIGH`)**: High exact-match accuracy, though localization conflicts (non-organellar DeepLoc or TargetP SP calls) should be routed to manual review rather than automatically deleted.
   - **`0.2–0.6` (`AMBIGUOUS_PM2`)**: Exact single-residue accuracy drops due to multi-start trimming, while `±2 aa` accuracy remains 82%–85%; inspect `pm2_mass` and the top two candidate positions jointly.
   - **`< 0.2` (`MANUAL_REVIEW`)**: Low confidence; manual inspection is advised.
3. **Scope boundaries**:
   - Primary evaluation scope is **plant organellar precursors** (predominantly plastid cTPs) with mature starts within residues `2–200`.
   - `scan-edits` reports model-based sequence sensitivity and Rule A/B N-degron classifications; it does **not** predict *in vivo* protein stability or half-life.

---

## Citation

If you use `reLocNT` in your research, please cite:

> Liu Z-Y, Buckler ES. Coordinate-audited prediction of plant organellar mature N-termini by minimal linear decoding of frozen protein language models. *ISMB/ECCB 2027 Proceedings* (*Bioinformatics*), 2027.
