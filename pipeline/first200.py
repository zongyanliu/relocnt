"""Low-complexity comparator on identical ESM-C features. No X1b outcomes enter training."""
from pathlib import Path
import sys
import numpy as np
import h5py, torch
from torch import nn
import torch.nn.functional as F
import r2_train as r
import x1_train_final as x
out=Path(__file__).resolve().parent
torch.set_num_threads(2)
dev="cuda"
pool,_=r.load_split()
tr,va=x.split_families(pool.family.to_numpy())
y,t=r.targets(pool)
tr=tr[t[tr]>=0]
va=va[t[va]>=0]
tv=np.concatenate([tr,va])
names=[line[1:] for line in (out/'eval.fa').read_text().splitlines() if line.startswith('>')]
assert not set(names).intersection(pool.sha)
N=len(tv)+len(names)
print('counts',len(tr),len(va),N)
xx=np.zeros((N,200,1152),np.float16)
lengths=[]
for ids,base,path in [(pool.id.iloc[tv],0,'r2'),(names,len(tv),'x1')]:
    with h5py.File('data/processed/'+path+'_emb_esmc.h5','r') as f:
        for k,i in enumerate(ids):
            a=f[i][:200]
            lengths.append(len(a))
            xx[k+base,:len(a)]=a
import pandas as pd
from extract_embeddings import embed_batch,load_model
from esm.sdk.api import ESMProtein
kind,tok,mod,_=load_model("esmc",dev)
seqs=pool.seq.iloc[tv].tolist()+(out/'eval.fa').read_text().splitlines()[1::2]
seqs=[s[:200] for s in seqs]
assert [len(s) for s in seqs]==lengths
take=np.flatnonzero(np.array(lengths)==200)
with torch.inference_mode():
    for i in range(0,len(take),16):
        ix=take[i:i+16]
        tokens=torch.stack([mod.encode(ESMProtein(sequence=seqs[j])).sequence for j in ix])
        with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
            emb=mod(sequence_tokens=tokens).embeddings[:,1:201].float().cpu().numpy().astype(np.float16)
        if i==0:
            for j in range(4):
                std=embed_batch(kind,tok,mod,[seqs[ix[j]]],dev,200)[0].astype(float)
                e=emb[j].astype(float)
                cos=(e*std).sum(1)/np.linalg.norm(e,axis=1)/np.linalg.norm(std,axis=1)
                print('batch check',cos.min(),abs(e-std).max())
                assert cos.min()>.999
        xx[ix]=emb
        if i%512==0:print(i,len(take))
del mod
X=torch.from_numpy(xx).to(dev).float()
valid=torch.arange(200,device=dev)[None,:] < torch.tensor(lengths,device=dev)[:,None]
valid[:,0]=False
Y=torch.tensor(t[tv],device=dev)
assert (Y>=1).all()
val=torch.arange(len(tr),len(tv),device=dev)
test=torch.arange(len(tv),N,device=dev)
def score(b):
    return model(X[b].transpose(1,2)).squeeze(1).masked_fill(~valid[b],-torch.inf)
for width in [15]:
    # Single linear convolution. The 15-residue version controls for local context.
    results=[]
    for seed in range(20261208,20261211):
        torch.manual_seed(seed)
        model=nn.Conv1d(1152,1,width,padding=width//2,bias=False).to(dev)
        opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-2)
        best,bad=np.inf,0
        for epoch in range(40):
            for b in torch.randperm(len(tr),device=dev).split(64):
                loss=F.cross_entropy(score(b),Y[b])
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                v=F.cross_entropy(torch.cat([score(b) for b in val.split(64)]),Y[val]).item()
                if v<best-1e-6:
                    best,bad=v,0
                    best_w=model.weight.detach().clone()
                else:
                    bad+=1
                if bad>=3:break
        with torch.no_grad():
            model.weight.copy_(best_w)
            results.append(torch.cat([score(b).softmax(1) for b in test.split(64)]).cpu().numpy())
        print(width,seed,epoch+1,best)
    np.savez_compressed(out/f"first200.npz",ids=names,pb=np.stack(results))
