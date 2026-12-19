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
from copy import deepcopy
raw=(out/'eval.fa').read_text().splitlines()
seq=pool.seq.iloc[tv].tolist()+raw[1::2]
assert len(seq)==N
letters='ACDEFGHIKLMNPQRSTVWYX'
idx=np.zeros((N,200),dtype=np.int64)
for i,s in enumerate(seq):
    idx[i,:len(s[:200])]=[letters.find(z)+1 if z in letters else 21 for z in s[:200]]
aa=F.one_hot(torch.tensor(idx,device=dev),num_classes=22)[:,:,1:].float()
lengths=[min(len(s),200) for s in seq]
valid=torch.arange(200,device=dev)[None,:] < torch.tensor(lengths,device=dev)[:,None]
valid[:,0]=False
Y=torch.tensor(t[tv],device=dev)
assert (Y>=1).all()
val=torch.arange(len(tr),len(tv),device=dev)
test=torch.arange(len(tv),N,device=dev)

def score(b):
    if task=='nonlinear':
        return model(X[b],L[b])[1]
    logits=model(aa[b].transpose(1,2)).squeeze(1)
    if task=='seqpos':
        logits=logits+model.pos
    return logits.masked_fill(~valid[b],-torch.inf)
L=torch.tensor(lengths,device=dev)
for task in ['sequence','seqpos','nonlinear']:
    if task=='nonlinear':
        xx=np.zeros((N,200,1152),np.float16)
        for ids,base,path in [(pool.id.iloc[tv],0,'r2'),(names,len(tv),'x1')]:
            with h5py.File('data/processed/'+path+'_emb_esmc.h5','r') as f:
                for k,i in enumerate(ids):
                    a=f[i][:200]
                    assert len(a)==lengths[k+base]
                    xx[k+base,:len(a)]=a
        X=torch.from_numpy(xx).to(dev).float()
    results=[]
    for seed in range(20261208,20261211):
        torch.manual_seed(seed)
        model=(r.R2Net() if task=='nonlinear' else nn.Conv1d(21,1,15,padding=7,bias=False)).to(dev)
        if task=='seqpos':model.pos=nn.Parameter(torch.zeros(200,device=dev))
        rate=1e-3 if task=='nonlinear' else 0.01
        opt=torch.optim.AdamW(model.parameters(),lr=rate,weight_decay=1e-2)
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
                    best_w=deepcopy(model.state_dict())
                else:
                    bad+=1
                if bad>=3:break
        with torch.no_grad():
            model.load_state_dict(best_w)
            results.append(torch.cat([score(b).softmax(1) for b in test.split(64)]).cpu().numpy())
        print(task,seed,epoch+1,best)
    np.savez_compressed(out/f"{task}.npz",ids=names,pb=np.stack(results))
