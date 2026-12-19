"""Ablate MS-tagged boundary supervision without changing the row set or class targets."""
import sys, hashlib, json, time
from pathlib import Path
from types import SimpleNamespace
import h5py
import numpy as np
import pandas as pd
import torch
sys.path.insert(0, str(Path("scripts").resolve()))
import r2_train as R
import r2b_diag as B
import x1_train_final as X
out=Path(__file__).resolve().parent
arm=sys.argv[1]
assert arm in {"maskMS","random"}
root=Path("reports/X1_external_20261209")
models=Path("models/x1_final_2026-12-09")
manifest=json.loads((models/"manifest.json").read_text())
assert X.sha(R.SPL/"pool.tsv")==manifest["pool_sha256"]
torch.set_num_threads(2)
dev="cuda"
start=time.time()
P,F,E,L,y,t=R.load_all(SimpleNamespace(emb=manifest["emb"]))
tr,va=X.split_families(P.family.to_numpy())
assert len(tr)==17260 and len(va)==1776
pack,cpu_pack=B.gpu_cache(E,L,dev)
B.check_cache(pack,cpu_pack,E,L,dev,n=4)
del E
ids=[s[1:] for s in (out/"eval.fa").read_text().splitlines() if s.startswith(">")]
assert not set(ids).intersection(P.sha)
with h5py.File("data/processed/x1_emb_esmc.h5","r") as f:
    target=[f[s][:] for s in ids]
lens=np.array([len(s) for s in target])
base=(t>=0)&P.ms_benchmark.to_numpy()
print("loaded",time.time()-start,len(ids),int(base.sum()))
def run(model,tag):
    R.pack=cpu_pack
    pc, pb=R.predict(model,np.arange(len(ids)),target,lens,dev)
    np.savez_compressed(out/f"{tag}.npz",ids=ids,pc=pc,pb=pb)
    print(tag,"prediction recorded",round(time.time()-start,2))
for seed in sorted(manifest["seeds"]):
    rec=manifest["seeds"][seed]
    if arm=="maskMS":
        assert X.sha(models/rec['file'])==rec['sha256']
        net=R.R2Net().to(dev)
        net.load_state_dict(torch.load(models/rec['file'],map_location=dev,weights_only=True))
        run(net,"full"+seed)
    rng=np.random.default_rng(int(seed)+1000)
    mask=base.copy()
    track={}
    for split,ix in [("train",tr),("val",va)]:
        for k,cls in R.CLS.items():
            candidates=ix[(y[ix]==cls)&(t[ix]>=0)]
            n=int(base[candidates].sum())
            if arm=="random":
                mask[candidates]=False
                mask[rng.choice(candidates,size=n,replace=False)]=True
            track[split+k]=(len(candidates),n)
    assert mask.sum()==base.sum()
    tt=t.copy()
    tt[mask]=-1
    print(seed,arm,track,hashlib.sha256(mask.tobytes()).hexdigest())
    R.pack=pack
    logs=[]
    model=R.fit(tr,va,None,L,y,tt,int(seed),dev,log=logs)
    print(seed,logs)
    run(model,arm+seed)
