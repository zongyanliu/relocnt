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
X=torch.from_numpy(xx).to(dev).float()
valid=torch.arange(200,device=dev)[None,:] < torch.tensor(lengths,device=dev)[:,None]
valid[:,0]=False
Y=torch.tensor(t[tv],device=dev)
assert (Y>=1).all()
val=torch.arange(len(tr),len(tv),device=dev)
test=torch.arange(len(tv),N,device=dev)
def score(b):
    return model(X[b].transpose(1,2)).squeeze(1).masked_fill(~valid[b],-torch.inf)
for width in [1,15]:
    # Single linear convolution. The 15-residue version controls for local context.
    results=[]
    weights=[]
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
            weights.append(best_w.cpu().numpy())
            model.weight.copy_(best_w)
            results.append(torch.cat([score(b).softmax(1) for b in test.split(64)]).cpu().numpy())
        print(width,seed,epoch+1,best)
    ref=np.load(out/f"linear{width}.npz")
    assert (ref['ids']==names).all()
    pb=np.stack(results)
    print('repeat error',abs(pb-ref['pb']).max())
    assert (pb.argmax(2)==ref['pb'].argmax(2)).all()
    np.savez_compressed(out/f"head{width}.npz",weights=np.stack(weights))
del X, xx
from paired import *
from extra import panel,challenge
def extra_predict():
    import torch,h5py
    import r2_train as R2
    import x3_train as X3
    import x1_train_final as X1
    from extract_embeddings import embed_batch,load_model
    torch.set_num_threads(2)
    d=panel().drop_duplicates('sha')
    db=challenge().drop_duplicates('sha')
    data=pd.concat([d,db]).drop_duplicates('sha')
    dev='cuda'
    kind,tok,mod,_=load_model("esmc",dev)
    embedded={}
    with h5py.File("data/processed/x1_emb_esmc.h5","r") as h,torch.inference_mode():
        for k,seq in read(R/'candidates/candidates.tsv').sample(5,random_state=20261209)[['sha','seq']].values:
            e=embed_batch(kind,tok,mod,[seq[:1022]],dev,1022)[0].astype(float)
            v=h[k][:].astype(float)
            cos=(e*v).sum(1)/np.linalg.norm(e,axis=1)/np.linalg.norm(v,axis=1)
            print("ESM-C consistency",cos.min(),abs(e-v).max())
            assert cos.min()>=0.999 and abs(e-v).max()<0.05
        for i,(k,s) in enumerate(zip(data.sha,data.seq)):
            embedded[k]=embed_batch(kind,tok,mod,[s[:1022]],dev,1022)[0]
            if i%100==0: print(i,len(data))
    del mod
    E=[embedded[k] for k in data.sha]
    lengths=np.array(list(map(len,E)))
    pred=pd.DataFrame(dict(sha=data.sha))
    features=torch.zeros((len(data),200,1152),device=dev)
    for i,e in enumerate(E):
        features[i,:min(len(e),200)]=torch.as_tensor(e[:200],device=dev).float()
    mask=torch.arange(200,device=dev)[None,:]<torch.tensor(lengths,device=dev)[:,None]
    mask[:,0]=False
    for width in [1,15]:
        probs=[]
        for w in np.load(OUT/f'head{width}.npz')['weights']:
            logits=F.conv1d(features.transpose(1,2),torch.as_tensor(w,device=dev),padding=width//2).squeeze(1)
            probs.append(logits.masked_fill(~mask,-torch.inf).softmax(1).cpu().numpy())
        pred[f'l{width}']=np.mean(probs,axis=0).argmax(1)+1
    pred.to_csv(OUT/'extra_linear.tsv',sep='\t',index=False)
extra_predict()
