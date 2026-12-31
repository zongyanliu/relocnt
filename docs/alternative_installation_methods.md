# Installation

Use **64-bit Python 3.12** for FASTA prediction. Start at the root of a checkout or an extracted source archive. The readout uses NumPy, h5py and PyTorch. The optional `embed` extra adds ESM for raw sequences. Choose one installation method.

| Environment | Recommended method |
|---|---|
| CPU, quick demonstration or HDF5 | [uv](#uv) |
| Existing Python environment, NVIDIA, AMD, Apple or Intel accelerator | [pip](#pip) and [device selection](#choose-a-device) |
| Conda or Mamba environment | [Conda](#conda) |
| Local distribution file | [Wheel](#wheel) |
| Isolated CPU runtime | [Docker](#docker) |

## uv

The lockfile uses PyTorch's CPU index on Linux and Windows and PyPI on macOS. No activation or separate pip installation is needed. Use `--no-sync` to preserve installed extras between runs.

```sh
uv sync --locked
uv run --no-sync relocnt-selfcheck
uv run --no-sync relocnt --example --out demo.tsv
```

For FASTA input, run `uv sync --locked --extra embed`, then `uv run --no-sync relocnt --devices`. The first encoding requires access to [ESM-C 600M](https://huggingface.co/biohub/ESMC-600M) unless the model is already local.

## pip

Create a virtual environment. On Linux or macOS use the following commands.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
```

On Windows use PowerShell.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If activation is disabled, use `.\.venv\Scripts\python.exe -m pip` and `.\.venv\Scripts\python.exe -m relocnt` directly. In either environment, install the desired PyTorch build first.

- Linux or Windows CPU only — `python -m pip install torch --index-url https://download.pytorch.org/whl/cpu`
- macOS — `python -m pip install torch`
- GPU — use the [backend-specific instructions below](#choose-a-device).

Install reLocNT from the checkout.

```sh
python -m pip install ".[embed]"
relocnt-selfcheck
relocnt --devices
```

For HDF5 and the example alone, use `python -m pip install .`. An existing compatible PyTorch build is reused. Keep this environment separate from `uv sync` to preserve your GPU build.

## Choose a device

Start with [PyTorch's installation selector](https://pytorch.org/get-started/locally/). Match the operating system, driver and compute platform. Install its recommended PyTorch wheel in the activated environment before running `python -m pip install ".[embed]"`. Device selection applies to the encoder. Cached features and the linear readout use the CPU.

| Hardware | PyTorch build | reLocNT option |
|---|---|---|
| NVIDIA on Linux or Windows | CUDA compatible with the driver | `--device cuda` or `--device cuda:1` |
| [AMD on supported Linux systems](https://docs.pytorch.org/docs/stable/notes/hip.html) | ROCm | `--device rocm:0` or `--device cuda:0` |
| [Apple silicon on macOS](https://docs.pytorch.org/docs/stable/notes/mps.html) | macOS wheel with MPS | `--device mps` |
| [Supported Intel GPUs](https://docs.pytorch.org/docs/stable/notes/get_start_xpu.html) | XPU | `--device xpu:0` |
| CPU | Any supported build | `--device cpu` |

`relocnt --devices` lists devices visible to PyTorch. The default `auto` selects the first visible CUDA/ROCm device, then MPS, XPU or CPU. An explicit unavailable device produces an error. PyTorch exposes ROCm devices through its CUDA interface. Indices start at zero and reflect the devices visible to the process. Each invocation uses one accelerator.

Linux CPU and NVIDIA H100 were exercised with the five FASTA examples. ROCm, MPS and XPU selection is implemented but awaits hardware validation. Operator coverage, supported cards and numerical precision depend on the installed backend. Start with the example FASTA on the selected device. For a backend error, try `--device cpu`.

```sh
relocnt --devices
relocnt example/plant_example.fasta --device auto --out encoded.tsv
```

## Conda

The environment file creates a Python environment with pip. Install PyTorch for your hardware as in [pip](#pip), then install reLocNT. Micromamba also supports the same environment file.

```sh
conda env create -f environment.yml
conda activate relocnt
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install ".[embed]"
relocnt-selfcheck
```

This example uses the Linux/Windows CPU index. On macOS use `python -m pip install torch` instead. For a GPU, replace the torch command with the vendor-specific one.

Some Conda installations also contact Anaconda default channels, which may require agreement to additional terms. For a conda-forge-only installation use a configured conda-forge environment or Micromamba. The following commands create a separate Linux CPU environment without shell activation.

```sh
micromamba env create -f environment.yml -n relocnt-cpu
micromamba run -n relocnt-cpu python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
micromamba run -n relocnt-cpu python -m pip install ".[embed]"
micromamba run -n relocnt-cpu relocnt-selfcheck
```

## Wheel

Install the published wheel with the encoder in an activated environment with a compatible PyTorch build.

```sh
python -m pip install "relocnt[embed] @ https://github.com/zongyanliu/relocnt/releases/download/v0.3.0/relocnt-0.3.0-py3-none-any.whl"
relocnt scan-edits --help
```

For a local install, build with `uv build --wheel` or download the [wheel](https://github.com/zongyanliu/relocnt/releases/tag/v0.3.0) into `dist/`. Run these commands from the parent folder.

```sh
python -m pip install dist/relocnt-0.3.0-py3-none-any.whl
relocnt-selfcheck
relocnt --example --out demo.tsv
```

Add the encoder with `python -m pip install "dist/relocnt-0.3.0-py3-none-any.whl[embed]"`. On Linux or macOS the optional helper `bash scripts/install_release.sh` uses a local wheel when supplied as an argument and otherwise installs from the current checkout. It requires an active virtual environment or Conda environment.

## Docker

The default build includes the CPU readout, weights and example. Build from the project root. The example below uses a POSIX shell. In PowerShell use `"${PWD}:/work"` for the volume.

```sh
docker build -t relocnt:cpu .
docker run --rm --entrypoint relocnt-selfcheck relocnt:cpu
docker run --rm -v "$PWD:/work" relocnt:cpu --example --out docker-example.tsv
```

For CPU FASTA input, build the encoder variant. The second volume retains the downloaded model for subsequent runs.

```sh
docker build --build-arg WITH_ESM=1 -t relocnt:fasta .
docker run --rm -v "$PWD:/work" -v relocnt-cache:/root/.cache/huggingface relocnt:fasta example/plant_example.fasta --device cpu --out docker-sites.tsv
```

Use the native GPU installation for acceleration. The Dockerfile installs CPU wheels.

## Troubleshooting

- **Only cpu is listed.** Check the driver, scheduler allocation and the PyTorch build shown by `relocnt --devices`. A suffix of `+cpu` on Linux or Windows indicates the CPU build.
- **Missing esm.** Use the same environment for installation and execution. Run `python -m relocnt --devices` to check.
- **Model access error.** Check your access to the upstream weights, available disk space and connectivity. For offline work, supply [local files](usage.md#cached-features).
- **Out of memory.** Reduce `--batch-size` to 1, shorten the job by splitting the FASTA at record boundaries, or use `--device cpu`.
- **Output exists.** Choose another path. reLocNT creates new files and preserves existing ones.

[Back to the quick start](../README.md)
