#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
root=$(realpath ../..)
D=$root/dm1
V=$root/GeneCAD/genecad-blackwell/.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=${GPU:-0}
echo "72c81a47e508369e65935c89d13c760212300b3e5b80bf9c2563606a5a811360  $D/dl/zenodo/model0.pth" | sha256sum -c -
"$root/subcellular_localization/.venv/bin/python" -B - <<'PY'
import pandas as pd
q=pd.read_table('reference_pairs.tsv').drop_duplicates('sha')
p=pd.read_table('../../subcellular_localization/data/processed/r2_splits/pool.tsv')
p=p[p.sha.isin(q.sha)]
assert len(p)==len(q)
with open('paired_input.fa','w') as f:
    for row in p.itertuples():
        f.write(">"+row.sha+"\n"+row.seq+"\n")
PY
"$V" -Bu "$D/code/predict_deepmat.py" --vendor "$D/vendor/deepmat" --crflib "$D/pylibs_crf" --ism "$D/work/ism_model" --ckpt "$D/dl/zenodo/model0.pth" --fasta paired_input.fa --out ref_dm.jsonl
