# Reference choice in N-terminus prediction benchmarks

Code and position tables for a paired evaluation of predicted protein N-terminal
cleavage positions in plastid- and mitochondrion-targeted proteins. The analysis asks how
much a benchmark result depends on which experimentally supported start is treated as the
reference, and which method comparisons hold across every admissible choice.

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
