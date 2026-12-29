# Using reLocNT

The installed command is `relocnt`. The equivalent module form is `python -m relocnt`. For the uv setup prefix each command with `uv run --no-sync`.

## Input

Use complete plant precursor proteins with evidence of plastid or mitochondrial localization. Each FASTA record must have a unique first word in the header. Descriptions after that word are ignored. Both multi-line FASTA and `.gz` files work. Lowercase letters become uppercase and a single terminal stop symbol is removed. Internal stops, gaps and sequences shorter than two residues are rejected.

```sh
relocnt precursors.fasta --out sites.tsv --mature-fasta mature.fasta --top 3
```

## Output

One TSV row is written per input, in input order. Use a new path for each output. Read the position in the coordinate system of the full precursor.

| Column | Meaning |
|---|---|
| `protein` | FASTA identifier |
| `length` | Number of precursor residues |
| `mature_start` | One-based index of the first retained residue |
| `score` | Mean softmax weight of this site over three readouts |
| `alternatives` | Remaining sites in descending score order, comma-separated |
| `alt_scores` | Scores in the same order |
| `mature_length` | `length - mature_start + 1` |
| `mature_sequence` | Precursor suffix beginning at the predicted residue |

For a Python string `seq` the mature sequence is `seq[mature_start - 1:]`. A two-residue input has only one candidate and therefore a score of one regardless of biological plausibility. Use scores to prioritize site review. No score threshold determines the compartment.

## Cached features

To run from the provided feature example at the checkout root, use the following command.

```sh
relocnt example/plant_example.fasta --embeddings example/plant_example_embeddings.h5 --out cached.tsv
```

An HDF5 dataset must exist for each FASTA identifier. Store one row per residue with 1,152 columns from the final layer of frozen ESM-C 600M. Remove special tokens and start at residue 1. Encode up to 1,022 residues before taking the first 200 feature rows. For each protein of length L supply at least min(L, 200) real rows. Extra rows are ignored. Matrix shape checks cannot verify sequence identity. Match sequence versions and identifiers before scoring.

For raw FASTA without network access, use `--local-esmc` with a local ESM-C 600M model directory containing the configuration and weights. The original research environment with esm 3.3.0 uses a trusted 2024 .pth file instead. The library detects the SDK interface. Use only model files from a trusted source.

## Streaming and device options

```sh
relocnt precursors.fasta.gz --device cuda:0 --batch-size 4 --top 1 --out batch.tsv
```

`--batch-size` defaults to one. Larger values group similar lengths in windows of 512 records and run inputs shorter than 128 residues individually. The output order is restored before writing. Only the identifier set grows with the full input. Cached-feature runs use 32 records per group on CPU.

The readout always uses the CPU. A compatible CUDA backend can use bfloat16 autocasting for the encoder. Other devices use float32. Changing the device, encoder version or batch size can change scores and sometimes the ranking of close sites. Use the archived features for direct readout comparisons.

| Option | Default and purpose |
|---|---|
| `--out PATH` | Required new TSV file |
| `--mature-fasta PATH` | Optional new FASTA with predicted mature sequences |
| `--top K` | Five sites including the top call. Use 1 to omit alternatives. |
| `--example` | Use the bundled FASTA and HDF5 in place of an input file |
| `--embeddings PATH` | Load cached HDF5 features for a FASTA |
| `--local-esmc PATH` | Use a local encoder checkpoint instead of the default model cache |
| `--device NAME` | `auto`, `cpu`, `cuda[:N]`, `rocm[:N]`, `mps` or `xpu[:N]` |
| `--batch-size N` | Positive maximum encoder batch size. Default 1. |
| `--release DIR` | Override the bundled head using `DIR/head15.npz`, array key `weights` of shape (seeds, 1, 1152, 15) |
| `--devices` | List available devices and installed versions, then exit |
| `--version` | Show the package version |
| `--help` | Print the command reference |

[Installation and troubleshooting](alternative_installation_methods.md) · [Home](../README.md)
