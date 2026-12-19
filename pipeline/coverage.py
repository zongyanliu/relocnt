"""Split contribution from omitted sites. Match the number of reported hypotheses per known compartment."""
from paired import *
d=dataset()
# Check the first 200 residues against both reference sets, including partial proteins.
pool=read('data/processed/r2_splits/pool.tsv')
DMseq=Path('../dm1/vendor/deepmat/data/targetp.fasta').read_text().strip().split('>')[1:]
DMseq=[''.join(s.splitlines()[1:]).strip() for s in DMseq]
assert len(DMseq)==13005
d=d.merge(read(R/'candidates/candidates.tsv')[['sha','cid','seq']],validate='1:1',on=['sha','cid'])
for n in (70,200):
    d['common'+str(n)]=d.seq.str[:n].isin(set(pool.seq.str[:n]) | {s[:n] for s in DMseq})
print('prefixes in either reference',d.groupby('element')[['common70','common200']].sum())
data=[]
for el,h in d.groupby('element'):
    for ref in ['DeepMaT','TargetP']:
        dm=ref=='DeepMaT'
        for subset,f in [('all',h),('dual30',h[h.far]),('no70',h[~h.common70]),('noHuman',h[h.species.ne('human')]),
                         ('noICP',h[~h.datasets.str.contains('PXD070326')])]:
            called=(f.D if dm else f['T'])
            emitted=(f.prefix_ones>0 if dm else f.tp_mature.notna())
            a=(f.pred_mature-f.mature).abs()<=2
            b=((f.dm if dm else f.tp_mature)-f.mature).abs()<=2
            for key,pick in [('all',a|~a),('reportedSite',emitted),('noSite',~emitted),('wrongOrNoClass',~called),('correctClass',called),('bothCorrect',called&f.X)]:
                if pick.sum()<2:continue
                data.append(dict(el=el,ref=ref,subset=subset,measure=key,**contrast(f[pick],a[pick],b[pick])))
            # Select same number of X1 sites as class-appropriate calls by the comparator.
            # Re-sort within each family resample and recompute quota. Difference expressed per selected protein.
            for score_name,scores in [('siteConfidence',f.p_pred_mature),('product',f.p_pred_mature*f['p_'+el])]:
                ix=np.lexsort((f.sha.to_numpy(str),-scores.to_numpy()))
                aa=a.to_numpy()[ix]
                bb=(b&called).to_numpy()[ix]
                cc=called.to_numpy()[ix]
                k=cc.sum()
                labs,inv=np.unique(f.family.to_numpy()[ix],return_inverse=True)
                rng=np.random.default_rng(20261218)
                draws=rng.integers(len(labs),size=(4000,len(labs)))
                w=np.zeros(draws.shape,dtype=int)
                np.add.at(w,(np.arange(4000)[:,None],draws),1)
                w=w[:,inv]
                quota=w@cc
                taken=np.minimum(w,np.maximum(quota[:,None]-np.cumsum(w,axis=1)+w,0))
                assert (taken.sum(1)==quota).all()
                delta=(taken@aa-w@bb)/quota
                lo,hi=np.quantile(delta,[.025,.975])
                data.append(dict(el=el,ref=ref,subset=subset,measure='sameCount_'+score_name,n=k,families=len(labs),
                    x_hits=aa[:k].sum(),other_hits=bb.sum(),x=aa[:k].mean(),other=bb.sum()/k,
                    delta=(aa[:k].sum()-bb.sum())/k,lo=lo,hi=hi))
table=pd.DataFrame(data)
table.to_csv(OUT/'coverage.tsv',sep='\t',index=False,float_format='%.7f')
print(table.query("subset=='all'").round(4).to_string(index=False))
