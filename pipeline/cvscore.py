from evidence import *
preds=[]
for i in range(5):
    f={'fold':i}
    for model in ['cvlinear','cvdeep']:
        z=np.load(OUT/f'{model}_{i}.npz')
        if 'id' in f: assert (f['id']==z['ids']).all()
        f['id']=z['ids']
        f[model]=z['pb'].mean(0).argmax(1)+1
    preds.append(pd.DataFrame(f))
pool=read('data/processed/r2_splits/pool.tsv').query('boundary')
d=pd.concat(preds).merge(pool,on='id',validate='1:1')
assert len(d)==len(pool)==6040
assert d.groupby('family').fold.nunique().max()==1
d[['fold','id','family','element','ms_benchmark','mature','cvlinear','cvdeep']].to_csv(OUT/'outoffold.tsv',sep='\t',index=False)
rows=[]
for el,g in d.groupby('element'):
    for key,f in [('overall',g),('MS',g[g.ms_benchmark]),('nonMS',g[~g.ms_benchmark])]+[('fold'+str(i),g[g.fold==i]) for i in range(5)]:
        for k in [0,2]:
            a=f.cvlinear.sub(f.mature).abs()<=k
            b=f.cvdeep.sub(f.mature).abs()<=k
            rows.append(dict(test='cv',el=el,subset=key,vs='cvdeep',tol=k,**contrast(f,a,b)))
d=mainpanel()
z=np.load(OUT/'cvlinear_-1.npz')
ix=pd.Index(z['ids']).get_indexer(d.sha)
assert (ix>=0).all()
d['stripped']=z['pb'].mean(0)[ix].argmax(1)+1
d=d.merge(read(OUT/'forced.tsv').rename(columns={'name':'sha'}),on='sha',validate='1:1')
assert len(d)==865
for el,g in d.groupby('element'):
    for key,f in [('all',g),('low',g[g.far]),('ICP',g[g.datasets.str.contains('070326')]),('other',g[~g.datasets.str.contains('070326')])]:
        if len(f)==0:continue
        for k in [0,2]:
            for m in ['linear15','forced']:
                a=f.stripped.sub(f.ref).abs()<=k
                b=f[m].sub(f.ref).abs()<=k
                rows.append(dict(test='noICP_train',el=el,subset=key,vs=m,tol=k,**contrast(f,a,b)))
tab=pd.DataFrame(rows)
tab.to_csv(OUT/'replication.tsv',sep='\t',index=False,float_format='%.7f')
print(tab[~tab.subset.str.startswith('fold')].round(4).to_string(index=False))
