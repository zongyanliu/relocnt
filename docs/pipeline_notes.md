# Reproducing the analyses

## Current plant evaluation

The [results](REPORT.md) distinguish the 166-protein evaluation of the distributed weights from the separately fitted 388-protein experiment. Run the following from the project root with the manuscript's supplementary data extracted nearby. Adjust the path to match your copy.

```sh
python benchmark/plant.py ../Supplementary_Data/benchmark388.tsv
python ../Supplementary_Data/rescore.py recomputed
```

The first command uses the Python standard library. It checks panel membership, counts exact hits and prints the three comparisons on the proteins answered by each method. The second uses NumPy and pandas for the family bootstrap, sensitivity analyses and training comparisons. These commands read recorded predictions. Re-encoding, training and spectrum processing require additional inputs.

[recheck_counts.tsv](../benchmark/recheck_counts.tsv) and [recheck_subset.tsv](../benchmark/recheck_subset.tsv) summarize the corrected primary evaluation. To re-run the original filtering procedure from its study directory, set `HOMO2` to a folder containing `forward.dm`, `reverse.dm`, `forward.mm` and `reverse.mm`. Set `CHLOROP_OUT` to the corresponding ChloroP output before running the ChloroP check. The original search tools and their data must be obtained separately.

## Earlier reference sensitivity study

From the repository root run these checks without third-party dependencies.

```sh
python benchmark/score.py --check
python benchmark/score.py
python benchmark/bounds.py
```

The 498 paired records and 865 external records address how the choice of reference changes the result. These cohorts have different inclusion rules from the plant panels. See [table definitions](../benchmark/README.md), the [reference comparison plan](reference_plan.md) and the [cross-validation plan](crossval.md).

## Research code

The [pipeline](../pipeline) contains the source for data preparation, comparisons and historical analyses. It assumes the original study layout. Several scripts import training modules from [upstream](../pipeline/upstream) and read previously generated label tables and feature stores. The distribution includes the fitted linear weights and five example feature matrices. Full datasets, raw spectra, pretrained encoders and third-party tools are external inputs.

The installed prediction command now processes FASTA in windows. The large-scale timing configuration can be requested with `--batch-size 16 --top 1 --device cuda`. The original timing used an H100, the 2024 checkpoint and esm 3.3.0. Hardware, SDK version and sequence lengths affect runtime. Use the [offline self-check](../README.md#try-five-proteins-offline) to test installation without the research environment.
