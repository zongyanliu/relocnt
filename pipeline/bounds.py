"""Agreement and outcome sensitivity over fixed finite sets of supported starts, no training."""
from reference_analysis import *
from itertools import combinations
def external():
    s=read(OUT/'observations.tsv').query("panel=='X1b'").copy()
    r=reload_refs().query("panel=='X1b'")
    s=s.merge(r[['sha','up','best','sites']],on='sha',validate='1:1')
    assert len(s)==865 and s.ref.eq(s.up).all()
    s=s.rename(columns=dict(linear15='linear',nonlinear='deep'))
    s.DeepMaT=s.DeepMaT.where(s.DeepMaT>1)
    a=read(OUT/'paired_benchmark/external.tsv')
    assert s.sha.str[:16].map(a.set_index('protein').refB).eq(s.best).all()
    v=s.assign(protein=s.sha.str[:16])[['protein','sites','forced']]
    v['forced']=v.forced.astype(int)
    v.sort_values('protein').to_csv(OUT/'paired_benchmark/extra_sites.tsv',sep='\t',index=False)
    return s
def sums(t,refmode,k,cols):
    # form per-protein list of outcomes, take the bounds only after each paired difference
    u=t.reset_index(drop=True).copy()
    loc=[]
    for r in u.itertuples():
        positions={r.up,r.best} if hasattr(r,'best') else {r.refA,r.refB}
        if refmode=='allSupported':
            positions={int(i) for i in r.sites.split(',')}
        loc.extend((r.Index,p) for p in sorted(positions))
    ix,pos=map(np.asarray,zip(*loc))
    hits=pd.DataFrame({m:(abs(u[m].to_numpy()[ix]-pos)<=k).astype(int) for m in cols})
    diffs={}
    for i,j in combinations(cols,2):
        dv=(hits[i]-hits[j]).groupby(ix)
        diffs[i+'_'+j+'_min']=dv.min().to_numpy()
        diffs[i+'_'+j+'_max']=dv.max().to_numpy()
    return calc(u,diffs)
if __name__=='__main__':
    data=external()
    p=read(OUT/'paired_benchmark/paired.tsv')
    rows=[]
    for panel,t in [('paired',p),('external',data)]:
        cols=['linear','deep','DeepMaT','TargetP']
        if panel=='external': cols+=['forced']
        parts=[('all',t)]+list(t.groupby('element'))
        if panel=='external':
            parts+=[('low_'+el,v) for el,v in t[t.far.eq(True)].groupby('element')]
            parts+=[('emitted_'+el,v) for el,v in t[t.DeepMaT.notna()].groupby('element')]
        for key,u in parts:
            for mode in (['two'] if panel=='paired' else ['two','allSupported']):
                for k in [2,0]:
                    for v in sums(u,mode,k,cols):
                        rows.append(dict(panel=panel,subset=key,mode=mode,tol=k,**v))
    t=pd.DataFrame(rows)
    t.to_csv(OUT/'bounds.tsv',sep='\t',index=False,float_format='%.7f')
    print(t.query("tol==2 and subset in ['all','cTP','mTP'] and metric in ['linear_forced_min','linear_DeepMaT_min','linear_deep_min','linear_deep_max']").round(4).to_string(index=False))
