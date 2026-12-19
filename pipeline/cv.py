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
pool,folds=r.load_split()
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
X=torch.from_numpy(xx).to(dev).float()
valid=torch.arange(200,device=dev)[None,:] < torch.tensor(lengths,device=dev)[:,None]
valid[:,0]=False
Y=torch.tensor(t[tv],device=dev)
assert (Y>=1).all()
df=pool.iloc[tv].reset_index(drop=True)
L=torch.tensor(lengths,device=dev)
task=sys.argv[1]
assert task in ['cvlinear','cvdeep']
def score(b):
    if task=='cvdeep':return model(X[b],L[b])[1]
    return model(X[b].transpose(1,2)).squeeze(1).masked_fill(~valid[b],-torch.inf)
from copy import deepcopy
for fold in ([-1,0,1,2,3,4] if task=='cvlinear' else [0,1,2,3,4]):
    if fold<0:
        split=np.arange(len(tv))<len(tr)
        allow=~df.sources.str.contains('ICP55').to_numpy()
        it,iv,ie=np.where(split&allow)[0],np.where(~split&allow)[0],np.arange(len(tv),N)
        ids=names
    else:
        role=df.id.map(folds[folds.fold==fold].set_index('id').role)
        assert not role.isna().any()
        assert role.groupby(df.family).nunique().max()==1
        it,iv,ie=[np.flatnonzero(role==z) for z in ['train','val','test']]
        ids=df.id.iloc[ie].to_numpy(str)
    print('partition',fold,len(it),len(iv),len(ie))
    train,val,test=(torch.tensor(z,device=dev) for z in [it,iv,ie])
    results=[]
    for seed in range(20261208,20261211):
        torch.manual_seed(seed)
        model=(r.R2Net() if task=='cvdeep' else nn.Conv1d(1152,1,15,padding=7,bias=False)).to(dev)
        opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-2)
        best,bad=np.inf,0
        for epoch in range(40):
            for b in train[torch.randperm(len(train),device=dev)].split(64):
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
        print(task,fold,seed,epoch+1,best)
    np.savez_compressed(out/f"{task}_{fold}.npz",ids=ids,pb=np.stack(results))
