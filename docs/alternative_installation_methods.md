# Installing ntermset

`ntermset` is a small convolutional head with frozen thresholds. Scoring runs on CPU in
well under a second per protein, so none of these methods needs a GPU. A GPU helps only
when embedding many sequences with the language model.

Two levels of dependency are worth distinguishing:

| what you want to do | needs |
| --- | --- |
| score from precomputed embeddings, or run the self-check | `numpy`, `h5py`, `torch` |
| score from a FASTA, embedding the sequences here | the above plus the `embed` extra |

The `embed` extra pulls in `esm` and, on first use, downloads the ESM-C 600M weights to
`~/.cache` (roughly 2.4 GB). Reviewers who only want to confirm the release reproduces do
not need it.

## From a pre-built wheel (recommended)

```bash
git clone https://github.com/zongyanliu/ntermset.git
cd ntermset

uv venv
source .venv/bin/activate
bash scripts/install_release.sh
```

The script prefers `dist/` if the wheel is already there, otherwise downloads it from the
matching GitHub release, then runs `ntermset-selfcheck`.

## From source with uv

```bash
git clone https://github.com/zongyanliu/ntermset.git
cd ntermset

uv sync --extra embed      # drop --extra embed if you will supply embeddings
source .venv/bin/activate
ntermset-selfcheck
```

## From source with pip and venv

```bash
git clone https://github.com/zongyanliu/ntermset.git
cd ntermset

python3 -m venv .venv
source .venv/bin/activate
# Install torch from the CPU index on its own, then the package.
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install '.[embed]'
ntermset-selfcheck
```

The two commands must stay separate. Giving the CPU index and PyPI together in one command
resolves to the CUDA build, because PyPI offers the same version number without the `+cpu`
local tag and wins. Installing torch first, from the CPU index alone, keeps the download to
a few hundred megabytes; the second command then finds the requirement already satisfied.

Either build works. The CPU index is a download-size choice, not a requirement.

## With conda or mamba

```bash
conda env create -f environment.yml
conda activate ntermset
pip install --no-deps .
ntermset-selfcheck
```

## Docker

```bash
git clone https://github.com/zongyanliu/ntermset.git
cd ntermset
docker build -t ntermset:0.2.0 .

# Score a FASTA from the current directory
docker run --rm -v "$PWD:/work" ntermset:0.2.0 \
  precursors.fasta --out positions.tsv --mature-fasta mature.fasta

# Reproduce the shipped example
docker run --rm --entrypoint ntermset-selfcheck ntermset:0.2.0
```

The build runs `ntermset-selfcheck` as its last step, so an image that builds is an image
whose release reproduces.

The image carries CPU PyTorch and not the `embed` extra, so give it embeddings with
`--embeddings`, or add `esm` and a CUDA base if you want it to embed sequences itself.

## Singularity or Apptainer

For clusters that do not run Docker:

```bash
git clone https://github.com/zongyanliu/ntermset.git
cd ntermset
docker build -t ntermset:0.2.0 .
docker save ntermset:0.2.0 -o ntermset.tar
singularity build ntermset.sif docker-archive://ntermset.tar

singularity run --bind "$PWD:/work" ntermset.sif proteins.fasta --out sets.tsv
singularity exec ntermset.sif ntermset-selfcheck
```

If the cluster has no Docker either, build the image on a machine that does and copy the
`.sif` across, or pull the published image once a release exists.

## On an HPC batch system

Scoring a few thousand proteins from precomputed embeddings is a single short CPU job and
needs no array or GPU allocation:

```bash
#!/bin/bash
#SBATCH --job-name=ntermset
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00

source /path/to/ntermset/.venv/bin/activate
ntermset precursors.fasta --out positions.tsv --mature-fasta mature.fasta --embeddings embeddings.h5
```

Embedding a large proteome is the part worth sending to a GPU node. Do that once, keep
the HDF5, and score from it.

There is no cloud-provisioning section here on purpose: the work is too small to be worth
renting a machine for.

## Checking an install

```bash
ntermset-selfcheck
```

It rescores the five bundled proteins from their bundled embeddings on CPU, compares the
predictions against the expected output, and reports how many have their observed start
inside the set. The shipped release gives three of five at nominal 80 per cent and four of
five at nominal 90 per cent, and prints `release reproduces the shipped example exactly`.
A mismatch exits non-zero.
