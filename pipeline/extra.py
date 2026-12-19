"""Secondary stress tests on X8, X9, E1 and DM1, all have already been used in the project."""
from paired import *
import sys
def panel():
    a=read('reports/E1_20261211/rows.tsv').query('x3_tier_P').merge(
        read('reports/X6_20261210/test/proteins.tsv')[['sha','cid','seq']],on=['sha','cid'],validate='1:1')
    a=a.assign(panel="E1",element=a.exp)
    b=[]
    for label,which in [('X8','tier_X8'),('X9','tier_P')]:
        p=Path('reports/'+label+'_20261210')
        d=read(p/'scored_rows.tsv').query(which).merge(read(p/'predictions/embed_input.tsv')[['sha','seq']],on='sha',validate='1:1')
        if label=='X9': d['element']='cTP'
        b.append(d.assign(panel=label))
    data=pd.concat([a]+b,ignore_index=True)
    data=data[~data.sha.isin(read('data/processed/r2_splits/pool.tsv').sha) & ~data.sha.isin(dataset().sha)]
    assert (data.seq.map(lambda s:hashlib.sha256(s.encode()).hexdigest())==data.sha).all()
    return data

def challenge():
    raw=Path('../dm1/work/eval/ch_clean.fasta').read_text().strip().splitlines()
    dm=read('reports/DM1_20261218/frozen/ch_clean.tsv')
    dm['seq']=dm.acc.map(dict(zip([r[1:] for r in raw[::2]],raw[1::2])))
    assert (dm.seq.map(lambda s:hashlib.sha256(s.encode()).hexdigest())==dm.sha).all()
    return dm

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
    root=Path("models/x1_final_2026-12-09")
    man=json.loads((root/'manifest.json').read_text())
    output=[]
    for seed,rec in sorted(man['seeds'].items()):
        w=root/rec['file']
        assert X1.sha(w)==rec['sha256']
        model=R2.R2Net().to(dev)
        model.load_state_dict(torch.load(w,map_location=dev,weights_only=True))
        output.append(R2.predict(model,np.arange(len(data)),E,lengths,dev))
    cl,site=(np.mean(x,axis=0) for x in zip(*output))
    pd.DataFrame(dict(sha=data.sha,x_site=site.argmax(1)+1,x_class=np.array(['NEG','SP','mTP','cTP'])[cl.argmax(1)])).to_csv(OUT/'extra_x1.tsv',sep='\t',index=False)

if __name__=='__main__':
    if sys.argv[1]=='write':
        d=panel()
        print(d.groupby(['panel','element']).size())
        d=d.drop_duplicates('sha')
        (OUT/'extra.fa').write_text(''.join(f'>{k}\n{s}\n' for k,s in zip(d.sha,d.seq)))
    elif sys.argv[1]=='predict': extra_predict()
