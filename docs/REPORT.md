# Evaluating mature starts

The target is the first observed mature residue in the full precursor. The last removed residue has a coordinate one smaller. The separate audit found 440 entries needing an increment, 212 needing no shift, six needing other corrections and seven unresolved entries. A uniform increment would mislabel 218 of 658 resolvable records.

## Primary evaluation

The shipped weights were fitted on 5,523 position-labelled sequences and selected on 517 validation sequences. The supervision covers plastid, mitochondrial and secretory precursors from multiple taxa. The primary evaluation retained 166 plant proteins in 145 families after screening against all 6,040 labelled sequences. A qualifying hit from either search direction in DIAMOND or MMseqs2 required at least 30% identity, 50% coverage of both sequences and an expectation value at most 10⁻⁵.

| Method | Returned | Exact | Within two residues |
|---|---:|---:|---:|
| reLocNT | 166 | 85 | 127 |
| MULoc-target | 132 | 73 | 111 |
| DeepMaT | 139 | 67 | 111 |
| TargetP 2.0 | 117 | 54 | 80 |

The denominator is 166 for all four methods. Missing predictions count as misses. reLocNT recovered 76 of 150 plastid starts and 9 of 16 mitochondrial starts. The small mitochondrial group limits inference. The [archived counts](../benchmark/recheck_counts.tsv) and [paired comparisons](../benchmark/recheck_subset.tsv) cover the original subset of methods.

## Expanded evaluation

The expanded panel contains the primary 166 and uses separately fitted weights. The bundled head should be evaluated against the primary table. The expanded results summarize a retrospective comparison and cannot serve as a second independent validation.

| Comparator | Exact across 388 | reLocNT vs comparator on returned sites | Difference in percentage points (95% CI) |
|---|---:|---:|---:|
| MULoc-target | 159 | 167 vs 159 of 313 | +2.56 (−3.02 to 8.25) |
| DeepMaT | 158 | 179 vs 158 of 343 | +6.12 (1.25 to 10.98) |
| TargetP 2.0 | 140 | 158 vs 140 of 304 | +5.92 (0.33 to 11.54) |

The expanded fit recovered 194 of 388 sites. Each row holds protein identity fixed for the comparison on returned sites. The intervals use 10,000 paired family bootstrap draws and are unadjusted. After adjustment for these three comparisons only the DeepMaT interval excluded zero. On the 260 proteins answered by all four methods, the counts were 135, 128, 127 and 126 in the order of the primary table. Each paired interval included zero.

Direct screening identified four residual homologs in the expanded comparison. Excluding the affected queries left 193 hits among 384 proteins. Alternatively, refitting after removing the four implicated development families retained all 388 top calls.

## Reproduction

The [offline self-check](../README.md#try-five-proteins-offline) tests software consistency. The [analysis guide](pipeline_notes.md) distinguishes the plant panels from the separate historical sensitivity study. For the complete family bootstrap, use the manuscript's supplementary tables and `rescore.py`. Exposure of the frozen encoder and external tools to related sequences cannot be excluded.
