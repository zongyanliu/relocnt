"""Compute diagnostics from the six refits and three original X1 checkpoints."""
from paired import *
d=dataset()
rows=[]
for arm in ['full','maskMS','random']:
    prob=[]
    for seed in range(20261208,20261211):
        r=np.load(OUT/f'{arm}{seed}.npz')
        assert np.allclose(r['pb'].sum(1),1)
        p=pd.Index(r['ids']).get_indexer(d.sha)
        assert np.min(p)>=0
        prob.append(r['pb'][p])
        d[arm+str(seed)]=prob[-1].argmax(1)+1
    d[arm]=np.mean(prob,axis=0).argmax(1)+1
assert d.full.eq(d.pred_mature).all()
print("Reproduced all",len(d),"site predictions.")
for el,g in d.groupby('element'):
    for panel,q in [('all',g),('TP',g[g['T']]),('dm',g[g.D]),('dual30',g[g.far]),('noICP55',g[~g.datasets.str.contains('070326')])]+[
        (sp,s) for sp,s in g.groupby('species') if len(s)>10]:
        for seed in ['','20261208','20261209','20261210']:
            for armA,armB in [('full','maskMS'),('full','random'),('random','maskMS')]:
                for k in [2,0] if not seed else [2]:
                    a=q[armA+seed].sub(q.mature).abs()<=k
                    b=q[armB+seed].sub(q.mature).abs()<=k
                    rows.append(dict(el=el,panel=panel,seed=seed or 'ensemble',method=armA,vs=armB,tol=k,**contrast(q,a,b)))
tab=pd.DataFrame(rows)
tab.to_csv(OUT/'ablation.tsv',sep='\t',index=False,float_format='%.7f')
print(tab.query("panel=='all' and tol==2").round(4).to_string(index=False))
print(tab.query("panel in ['dual30','TP','noICP55'] and method=='random' and seed=='ensemble' and tol==2").round(4).to_string(index=False))
