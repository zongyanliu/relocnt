"""Exploratory head and coverage checks. Linear15 minus comparison in all rows."""
from paired import *
from extra import panel,challenge

def mainpanel():
    d=dataset()
    for name in ['sequence','seqpos','linear1','linear15','nonlinear']:
        obj=np.load(OUT/(name+'.npz'))
        ix=pd.Index(obj['ids']).get_indexer(d.sha)
        assert (ix>=0).all()
        arr=obj['pb'][:,ix,:]
        d[name]=arr.mean(0).argmax(1)+1
        if name=='linear15':
            d['confidence']=arr.mean(0).max(1)
            for j in range(3):d['seed'+str(j)]=arr[j].argmax(1)+1
    return d.rename(columns={'pred_mature':'X1','tp_mature':'TargetP','mf_mature':'MitoFates','mature':'ref','dm':'DeepMaT'})

def extras():
    x=read(OUT/'extra_x1.tsv').merge(read(OUT/'extra_linear.tsv'),on='sha',validate='1:1')
    dv=pd.read_json(OUT/'extra_dm.jsonl',lines=True).rename(columns={'name':'sha'})
    d=panel().merge(x,on='sha',validate='m:1').merge(dv[['sha','n_ones']],on='sha',validate='m:1')
    d=d.query("panel!='E1'").copy()
    d['DeepMaT']=d.n_ones+1
    ref=Path('reports/DM1_20261218/frozen')
    dm=pd.read_json(ref/'deepmat_ch261.jsonl',lines=True).rename(columns={'name':'acc'})
    fam=read(ref/'ch30_cluster.tsv',names=['family','acc'],header=None)
    q=challenge().merge(x,on='sha',validate='m:1').merge(dm[['acc','n_ones']],on='acc',validate='1:1').merge(fam,on='acc',validate='1:1')
    q['DeepMaT']=q.n_ones+1
    q['element']='cTP'
    assert len(q)==261
    q=q.assign(panel='DM1_A',p=q.site+1)
    t=pd.concat([d,q,q.assign(panel='DM1_B',p=q.site)],ignore_index=True)
    return t.rename(columns={'x_site':'X1','tp_mature':'TargetP','p':'ref','l1':'linear1','l15':'linear15'})

def evaluate(d):
    bind=read(OUT/'forced.tsv')
    d=d.copy()
    d['key']=d.sha.where(~d.panel.str.startswith('DM1_'),d.acc)
    d=d.merge(bind.rename(columns={'name':'key'}),on='key',validate='m:1',how='left')
    assert d.native.eq(d.DeepMaT).all()
    keep='panel element species datasets sha family ref linear15 confidence linear1 X1 nonlinear sequence seqpos DeepMaT forced TargetP MitoFates far'.split()
    d[keep].to_csv(OUT/'observations.tsv',sep='\t',index=False)
    rows=[]
    for (p,el),g in d.groupby(['panel','element']):
        sets=[('all',g),('emitted',g[g.DeepMaT>1]),('silent',g[g.DeepMaT==1])]
        if p=='X1b':
            bi=g.far.eq(True)
            other=~g.datasets.str.contains('070326')
            sets.extend([('dual30',g[bi]),('dual90',g[g.near.eq(False)]),('noICP',g[other]),
                        ('dual30noICP',g[bi&other]),('correctDM',g[g.D.eq(True)]),('correctTP',g[g['T'].eq(True)]),
                        ('direct',g[~g.evidence.str.fullmatch('RBH:[^;]+')]),('single',g[g.n_sites.eq(1)]),
                        ('multi',g[g.n_sites.gt(1)]),('mostPSM',g.assign(ref=g.mature_most_psm))])
            for name,h in g.groupby('species'):
                sets.extend([('only_'+name,h),('omit_'+name,g[g.species!=name])])
        if p.startswith('DM1_'):sets.append(('uniq',g.drop_duplicates('sha')))
        for test,f in sets:
            if len(f)<2:continue
            for m in 'DeepMaT forced TargetP MitoFates X1 linear1 nonlinear sequence seqpos seed0 seed1 seed2'.split():
                if m=='MitoFates' and el=='cTP':continue
                if not f[m].notna().any() and not (m in ['TargetP','MitoFates'] and p=='X1b'): continue
                for k in ([0,1,2] if test=='all' else [0,2]):
                    a=f.linear15.sub(f.ref).abs()<=k
                    b=f[m].sub(f.ref).abs()<=k
                    if m=='DeepMaT':b=b&f.DeepMaT.gt(1)
                    rows.append(dict(panel=p,el=el,subset=test,vs=m,tol=k,**contrast(f,a,b)))
    t=pd.DataFrame(rows)
    t.to_csv(OUT/'evidence.tsv',sep='\t',index=False,float_format='%.7f')
    print(t.query("tol==2 and subset=='all' and vs in ['DeepMaT','forced','linear1','X1','nonlinear','TargetP','MitoFates']").round(4).to_string(index=False))

if __name__=='__main__':
    evaluate(pd.concat([mainpanel().assign(panel='X1b'),extras()],ignore_index=True))
