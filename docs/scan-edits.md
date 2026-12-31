# Reviewing single substitutions in plant organellar precursors

Use a plant protein with independent evidence of plastid or mitochondrial targeting. This command does not predict localization, protein half-life, folding, processing efficiency, or the activity of an edited construct. A sequence change may change targeting itself.

## Inspect wild-type scores

With the basic wheel installed, try `relocnt scan-edits --example --out-dir demo --markdown`. The five bundled precursors use cached features on CPU. This example only evaluates the wild types. For your own sequences use `relocnt scan-edits plants.fa --summary-only --out-dir wild` after installing the encoder. Both paths populate `summary.tsv` with zero edits tested, leave the best-edit columns blank and write only a header in `mutants.tsv`. Neither uses a substitution window. The original `relocnt predict` table stays unchanged.

## Run a first scan

In a fresh Python 3.12 environment, install this checkout with the encoder extra. Existing PyTorch installations for CUDA, ROCm, Apple or Intel accelerators are supported through the prediction backend. Run the device check to see the backends visible to this environment.

~~~sh
python -m pip install ".[embed]"
relocnt --devices
relocnt-selfcheck
relocnt scan-edits example/plant_example.fasta --ids X1b_cTP_maize_010685cd --device cpu --out-dir first-scan --markdown
~~~

A substitution scan requires the encoder even when wild-type features are available. Each mutant receives its own forward pass. The offline self-check only checks the original readout. Use the following commands with your own FASTA.

~~~sh
relocnt scan-edits plants.fa.gz --out-dir edits --markdown
relocnt scan-edits plants.fa.gz --ids AT5G24020,AT2G01110 --mode ala --out-dir alanine
relocnt scan-edits plants.fa.gz --ids AT5G24020 --mode sat --window -5:3 --batch-size 8 --device cuda --out-dir saturation
~~~

The first FASTA word is the identifier. Keep identifiers unique. Use --local-esmc with a compatible local model file or directory. The default --batch-size is 1. Sequences shorter than 128 residues run individually and the encoder sees at most 1,022 residues. Wild types and mutants are batched separately through the existing predictor. Compare outputs using identical ordered inputs, backend, model version, precision and batch size. Filtering input can change batching. Small floating-point differences can swap close candidates.

The default cap is 50 selected inputs. Pass --ids or set --max-seqs explicitly. --force removes only the cap. Existing results are never overwritten. Raising the cap can entail substantial compute. Avoid whole-proteome scans.

## Coordinates and compute

The first predicted mature residue has one-based position r and offset 0 (P1′). Offsets −5 through −1 are P5 through P1. The inclusive default −5 through +3 spans nine positions and ends at P4′. Use --window -5:2 for P5 through P3′. Positions beyond either sequence end or the encoder limit are skipped. Only canonical residues are replaced. No-op substitutions are omitted.

| Mode | Single substitutions | Maximum per full default window |
| --- | --- | ---: |
| construct | A, S, V, G or T at r and R to A at −2 or −3, subject to the window | 7 |
| ala | Each non-A position to alanine | 9 |
| sat | Each position to all other canonical residues | 171 |

No mode evaluates combinations. A shift means the predicted top position changed. A change to the initiator, the mature product or the cargo may be impractical. Check the full precursor context before interpreting any result.

## Read the results

- summary.tsv lists the two highest-scoring starts, their difference, the mass within two positions of the first, and Shannon entropy in bits. A protein with only one candidate has blank secondary fields and margin. Scores rank the mean of three per-head softmax profiles over positions 2 through min(200, length). They are uncalibrated. Use the maximum for exact-site ranking and local mass for neighborhood ranking.
- Scores above 0.6 are HIGH, those below 0.2 are MANUAL_REVIEW, and the closed interval [0.2, 0.6] is AMBIGUOUS_PM2. These categories do not measure the probability that an individual call is correct.
- Rule A uses AVSTGM, RKHFYWLI, DENQC and P. Rule B splits FYWL, M and the remainder. Both follow the paper's descriptive bins. Names such as CLPS_TARGET encode membership only. The plastid grouping has no established mitochondrial interpretation. UNKNOWN denotes an unclassified residue. shift_flip_risk checks transitions out of AVSTGM to another known group at either existing neighbor. The intermediate band adds SHIFT_DESTABILIZING_RISK for a positive flag. No experimental degradation rate is implied.
- mutants.tsv reports the original site score after the edit, its change relative to wild type, the new peak, the change in peak margin and classes at the new peak. Position and offset refer to the edited residue. Changes are computed before rounding.
- report.md is optional. README.txt always records interpretation limits. Candidate lists sort by decreasing change at the original site, breaking ties by edit string. Empty best-edit fields mean no substitution met the criterion.

| Tag | Model criterion in order |
| --- | --- |
| DISRUPTIVE | Peak moved or original-site score dropped by more than 0.10 |
| STABILIZING_SAFE | P1′ moved from another known class into AVSTGM, peak stayed fixed, drop at most 0.05 |
| SHARPENING | Fixed peak, original-site score increased by at least 0.05 and margin increased |
| NEUTRAL | No preceding criterion applied |

The two independent Boolean fields retain overlaps between sharpening and the sequence-class criterion. The label STABILIZING_SAFE is a screening shorthand. An edit with this label can reduce half-life, impair import or change folding. NEUTRAL is a residual category without a statistical test.
