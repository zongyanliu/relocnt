#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
root=$(realpath ../..)
D=$root/dm1
V=$root/GeneCAD/genecad-blackwell/.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=${GPU:-1}
echo "72c81a47e508369e65935c89d13c760212300b3e5b80bf9c2563606a5a811360  $D/dl/zenodo/model0.pth" | sha256sum -c -
echo "6a799aae2a1820957545c49bd71b4171fbf3ff68b2b21b35bff63de02cac672d  $D/work/eval/ch_clean.fasta" | sha256sum -c -
cat "$D/work/eval/ch_clean.fasta" eval.fa > comparison.fa
"$V" -Bu "$D/code/predict_deepmat.py" --vendor "$D/vendor/deepmat" --crflib "$D/pylibs_crf" --ism "$D/work/ism_model" --ckpt "$D/dl/zenodo/model0.pth" --fasta comparison.fa --out deepmat.jsonl
