"""Produce de-identified position tables from existing out-of-fold and Tier P prediction files."""
from reference_analysis import *
import hashlib
out=OUT/'paired_benchmark'
out.mkdir(exist_ok=True)
def hid(s):
    return hashlib.sha256(str(s).encode()).hexdigest()[:16]
def export(t,file):
    t=t.copy()
    assert not t.sha.duplicated().any()
    t['protein']=t.sha.str[:16]
    t['family']=t.family.map(hid)
    t=t.rename(columns={'cvlinear':'linear','cvdeep':'deep','tp':'TargetP','dm':'DeepMaT'})
    t['DeepMaT']=t.DeepMaT.where(t.DeepMaT>1)
    cols='protein family element species refA refB linear deep DeepMaT TargetP'.split()
    for col in cols[4:]:t[col]=t[col].astype('Int64')
    t[cols].sort_values('protein').to_csv(out/file,index=False,sep='\t')
a=read(OUT/'ref_predictions.tsv').query('active').sort_values('panel',ascending=False).drop_duplicates('sha').copy()
assert len(a)==498
a['refA']=a.mature
a['refB']=a.up
export(a,'paired.tsv')
b=read(OUT/'observations.tsv').query("panel=='X1b'").merge(dataset()[['sha','mature','mature_most_psm']],on='sha',validate='1:1')
assert len(b)==865 and set(a.sha).isdisjoint(b.sha)
assert np.all(b.ref==b.mature)
export(b.rename(columns=dict(linear15='linear',nonlinear='deep',mature='refA',mature_most_psm='refB')),'external.tsv')
a['kind']=np.where(a.ms_benchmark,'MS_flag','other')
rows=[]
for name,v in [('all',a),('noICP',a[~a.sources.str.contains('ICP55')]),('MS',a[a.ms_benchmark]),('AequalX1',read(OUT/'ref_predictions.tsv').query('active').sort_values('panel').drop_duplicates('sha')),
              ('allWithFlags',read(OUT/'ref_predictions.tsv').sort_values('panel',ascending=False).drop_duplicates('sha'))]:
    for k in [0,2]:
        for m in ['cvlinear','cvdeep','dm','tp']:
            x=v[m].sub(v.mature).abs().le(k).astype(int)
            y=v[m].sub(v.up).abs().le(k).astype(int)
            rows.extend(dict(group=name,model=m,tol=k,**r) for r in calc(v,dict(A=x,B=y,delta=x-y,flip=abs(x-y),incompatible=v.up.sub(v.mature).abs()>(2*k))))
pd.DataFrame(rows).to_csv(OUT/'reference_robustness.tsv',sep='\t',index=False,float_format='%.7f')
# Recompute conditional CV rates on original eligible subset for the older report.
c=folds().query("eval_ok and element!='SP'").rename(columns={'mature':'ref','cvlinear':'linear15'})
m=pd.concat([b.assign(origin='X1b'),c.assign(origin='R2')])
m['band']=pd.cut(m.ref,[0,30,60,100,200])
m['hit']=m.linear15.sub(m.ref).abs()<=2
stats=m.groupby(['element','origin','band']).hit.agg(['sum','size','mean'])
print(stats)
stats.to_csv(OUT/'eligible_bands.tsv',sep='\t',float_format='%.7f')
for el,g in stats.groupby(level=0):
    print(el,'adjusted',np.average(g.loc[el,'R2']['mean'],weights=g.loc[el,'X1b']['size']))
