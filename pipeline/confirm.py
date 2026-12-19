"""Last checks with native and constrained decoding. No changes to the readout."""
from paired import *
o=read(OUT/'observations.tsv').query("panel=='X1b'").copy()
d=read(OUT/'outoffold.tsv').query("element!='SP'").rename(columns={'cvlinear':'linear15','mature':'ref'})
a=read(OUT/'roundtrip.tsv')
s=np.load(OUT/'linear15.npz')
assert len(a)==910 and (s['ids']==a.key).all()
assert (s['pb'].mean(0).argmax(1)+1==a.observed_start_prediction_1based).all()
assert np.max(abs(s['pb'].mean(0).max(1)-a.peak_score))<.0001
b=np.load(OUT/'first200.npz')
ix=pd.Index(b['ids']).get_indexer(o.sha)
assert (ix>=0).all()
o['short']=b['pb'].mean(0)[ix].argmax(1)+1
rows=[]
for el,g in o.groupby('element'):
    for comp in ['forced','linear15','DeepMaT']:
        for k in [0,2]:
            rows.append(dict(el=el,method='short',vs=comp,tol=k,**contrast(g,g.short.sub(g.ref).abs()<=k,g[comp].sub(g.ref).abs()<=k)))
    for m in ['linear15','nonlinear','DeepMaT','forced','TargetP']:
        # Recount directly with Python integer comparisons.
        for k in (0,1,2):
            hits=sum(1 for x,y in zip(g[m],g['ref']) if pd.notna(x) and abs(int(x)-int(y))<=k)
            t=read(OUT/'evidence.tsv').query("panel=='X1b' and subset=='all' and el==@el and tol==@k")
            assert hits==(t.x_hits.iloc[0] if m=='linear15' else t[t.vs==m].other_hits.iloc[0])
    # Cluster-level sign randomization, two-sided exact null via integer counts.
    for m in ['linear15','short']:
        x=(g[m]-g.ref).abs().le(2).astype(int)-(g.forced-g.ref).abs().le(2).astype(int)
        z=x.groupby(g.family).sum()
        mass={0:1}
        for a1 in z[z!=0].tolist():
            aux={}
            for s0,v in mass.items():
                for i in [-1,1]:
                    k=s0+i*a1
                    aux[k]=aux.get(k,0)+v
            mass=aux
        print('sign test',el,m,sum(v for k,v in mass.items() if abs(k)>=abs(z.sum()))/sum(mass.values()))
t=pd.DataFrame(rows)
t.to_csv(OUT/'context.tsv',sep='\t',index=False,float_format='%.7f')
print(t.round(4).to_string(index=False))
m=pd.concat([o.assign(origin='X1b'),d.assign(origin='R2')])
m['band']=pd.cut(m.ref,[0,30,60,100,200])
m['hit']=m.linear15.sub(m.ref).abs()<=2
stats=m.groupby(['element','origin','band']).hit.agg(['sum','size','mean'])
stats.to_csv(OUT/'startbands.tsv',sep='\t',float_format='%.7f')
for el,g in stats.groupby(level=0):
    a=g.loc[el,'X1b']
    cv=g.loc[el,'R2']
    print(el,'CV standardized to X1b positions',np.average(cv['mean'],weights=a['size']))
