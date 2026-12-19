from reference_analysis import *
from itertools import combinations

def attach():
    p=read(OUT/'reference_pairs.tsv')
    z=pd.read_json(OUT/'ref_dm.jsonl',lines=True)
    assert z.n_ones.eq(z.prefix_ones).all() and z.n_tags.eq(200).all()
    z=z.assign(sha=z.name,dm=(z.n_ones+1).where(z.n_ones>0))
    t=read(R/'predictions/predictions.tsv').rename(columns={'tp_mature':'tp'})
    t['acc']=t.cid.str.split('|',regex=False).str[-1]
    x=read('reports/X8_20261210/scored_rows.tsv').rename(columns={'tp_mature':'tp'})
    a=pd.concat([t.assign(panel='X1b'),x.assign(panel='X8')])[['panel','sha','acc','tp']]
    q=p.merge(z[['sha','dm']],on='sha',validate='m:1').merge(a,on=['sha','acc','panel'],validate='1:1')
    assert len(q)==len(p)
    return q
def measures(f,k):
    result={}
    refs=['mature','up','best']
    models=['cvlinear','cvdeep','dm','tp']
    hit={m:{r:(f[m]-f[r]).abs().le(k).astype(int) for r in refs} for m in models}
    for m,sc in hit.items():
        result.update({m+'_'+r:a for r,a in sc.items()})
        result[m+'_switch']=abs(sc['mature']-sc['up'])
        result[m+'_bestSwitch']=abs(sc['mature']-sc['best'])
        result[m+'_fixedPSM']=abs(sc['up']-sc['best'])
    for r in refs:
        result['decoder_'+r]=abs(hit['cvlinear'][r]-hit['cvdeep'][r])
        result['tool_'+r]=abs(hit['dm'][r]-hit['tp'][r])
    for suffix in ['switch','bestSwitch','fixedPSM']:
        other='up' if suffix=='switch' else 'best'
        first='up' if suffix=='fixedPSM' else 'mature'
        for key,models in [('decoder',['cvlinear','cvdeep']),('tool',['dm','tp'])]:
            result[key+'_'+suffix+'_2x']=sum(result[m+'_'+suffix] for m in models)-result[key+'_'+first]-result[key+'_'+other]
    result['impossible']=(f.mature-f.up).abs().gt(2*k)
    result['disagree']=(f.mature-f.up).abs().gt(k)
    return calc(f,result)

def exact_studies(f):
    names=sorted({src for record in f.support for cnt in json.loads(record).values() for src in cnt})
    for a,b in combinations(names,2):
        v=f.copy()
        for key,name in [('mature',a),('up',b)]:
            v[key]=[min([int(p) for p,c in json.loads(record).items() if c.get(name,0)>=2],default=np.nan) for record in v.support]
        v=v.dropna(subset=['mature','up'])
        if len(v)>0:yield a+'_'+b,v.assign(best=v.up)

def main():
    p=attach()
    p.to_csv(OUT/'ref_predictions.tsv',sep='\t',index=False)
    rows=[]
    def analyze(label,f):
        for k in [2,0]:
            rr=measures(f,k)
            rows.extend(dict(group=label,tol=k,**r) for r in rr)
    for (panel,sp,el),v in p[p.active].groupby(['panel','species','element']):
        label=panel+'_'+sp+'_'+el
        analyze(label,v)
        for a,b in exact_studies(v):
            analyze(label+'_'+a,b)
        if sp=='human':
            analyze(label+'_noICP',v[~v.sources.str.contains('ICP55')])
            analyze(label+'_no016994',v[~v.support.str.contains('016994')])
    u=p[p.active].sort_values('panel',ascending=False).drop_duplicates('sha')
    assert len(u)==498
    analyze('pooled_unique',u)
    analyze('pooled_noICP',u[~u.sources.str.contains('ICP55')])
    analyze('pooled_commonSites',u[u.dm.notna()&u.tp.notna()])
    # Original Tier-P panels. Same identifications with two rules for summarizing the start.
    j=dataset()
    s=read(OUT/'observations.tsv').query("panel=='X1b'")
    e=j[['sha','element','family','mature','mature_most_psm','n_sites']].merge(s[['sha','linear15','nonlinear','TargetP','DeepMaT']],validate='1:1')
    e=e.rename(columns=dict(linear15='cvlinear',nonlinear='cvdeep',TargetP='tp',DeepMaT='dm',mature_most_psm='up'))
    e['dm']=e.dm.where(e.dm>1)
    e['best']=e.up
    for el,v in e.groupby('element'):
        analyze('TierP_'+el,v)
        analyze('TierP_multi_'+el,v[v.n_sites>1])
    res=pd.DataFrame(rows)
    res.to_csv(OUT/'ref_checks.tsv',sep='\t',index=False,float_format='%.7f')
    print(res.query('tol==2 and metric=="decoder_switch_2x"').round(3).to_string(index=False))
if __name__=='__main__':main()
