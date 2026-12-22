# Paired evaluation of protein N-terminal positions

Local review bundle. The entry point needs Python 3.9 or newer and uses only its standard library. From this directory run the following commands.

```bash
python3 -B score.py --check
python3 -B score.py
python3 -B bounds.py
```

The last two commands print the included counts.tsv and bounds.tsv respectively. No network, GPU or model installation is needed to check the point estimates. The scripts assess predictions already made. They do not retrain models, parse mass spectra or independently establish the biological validity of the labels.

## Files

- paired.tsv contains 498 distinct sequences in 400 protein families. refA is the consolidated training-pool reference on each held-out fold. refB is the earliest accepted start from the existing X1b or X8 author identifications. The two internal models use out-of-fold predictions. Each sequence and its entire R2 family were held out of both fitting and validation for its prediction. The public tools may have training overlap. There can be shared publications or experiments between the two references.
- external.tsv contains 865 X1b proteins in 690 families with no identical sequences in paired.tsv. refA is the earliest supported position and refB the position with the largest aggregate PSM count, ties resolved upstream. These are two summaries of the same observations. They provide a sensitivity analysis. They do not constitute separate experiments.
- extra_sites.tsv lists all accepted positions on each external protein, including refA and refB. forced is a diagnostic re-decoding of DeepMaT model0 requiring a start between residue 2 and the smaller of 200 and sequence length. This is a local adaptation.
- protein is a truncated sequence digest. family identifies a cluster within a table. element groups by prior organelle evidence. Every site is one-based, with higher positions further downstream. linear and deep are an ESM-C 15-position linear score and a matched site-only CNN–BiLSTM. DeepMaT and TargetP are native position outputs without applying a class filter. Blank positions count as misses. A position is a hit if its absolute distance from the reference is at most the tolerance.
- To score another tool, append its one-based predictions as a named column in a copy of a TSV that has the same six leading columns. Run python3 -B score.py your_table.tsv. Use the full table when comparing methods on missing calls.

## Reading the output

The number of proteins changing status is lost plus gained. The difference in hit counts between A and B is lost minus gained. Reference intervals are disjoint when the positions differ by more than twice the tolerance. In all bounds each model pair must share the chosen reference for each protein. Compute the paired difference for each allowed reference, take its minimum and maximum separately on each protein, and sum each endpoint. The bounds cover all possible row-wise choices in that reference set. The endpoints may reflect unrealistic policies and are conditional on observed sites. They are distinct from sampling intervals.

score.py considers refA and refB only. bounds.py uses every site in extra_sites.tsv, even those not selected by either rule. The included checks cover empty calls, exact boundaries, duplicated keys, separation between panels, and exhaustive enumeration of small reference assignments.

No third-party weights or raw sequences are included. This local bundle does not replace a public repository documenting inputs, provenance, fitting, permissions, and all sampling analyses.

## Corrected homology exclusion, 2026-12-22

`common_subset.tsv` and `counts.tsv` describe a 211-protein panel whose homology exclusion was
drawn against an earlier model's training pool, not this release's. `homology_recheck.py`
redoes it against all 6,040 sequences the shipped head actually saw, leaving 166 proteins in
145 sequence clusters; `recheck_counts.tsv`, `recheck_subset.tsv` and `recheck_reliability.tsv`
are its output and supersede the two older files. The README quotes the corrected numbers.
