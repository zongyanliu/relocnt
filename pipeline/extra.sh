#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
root=$(realpath ../..)
base=$PWD
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-1}
if [ "$1" = deepmat ]; then
    D=$root/dm1
    "$root/GeneCAD/genecad-blackwell/.venv/bin/python" -Bu "$D/code/predict_deepmat.py" --vendor "$D/vendor/deepmat" --crflib "$D/pylibs_crf" --ism "$D/work/ism_model" --ckpt "$D/dl/zenodo/model0.pth" --fasta extra.fa --out extra_dm.jsonl
else
    cd "$root/subcellular_localization"
    PYTHONPATH=scripts .venv/bin/python -Bu "$base/extra.py" predict
fi
