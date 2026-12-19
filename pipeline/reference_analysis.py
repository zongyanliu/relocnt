"""Compare switching labels and switching models on identical predictions. Run from project root."""
from reference_inputs import *
def calc(block,cols):
    v=np.stack([np.asarray(x,int) for x in cols.values()],axis=1)
    f,idx=np.unique(block.family.to_numpy(),return_inverse=True)
    totals=np.zeros((len(f),len(cols)+1),int)
    np.add.at(totals,idx,np.c_[v,np.ones(len(v),dtype=int)])
    rng=np.random.default_rng(20261219)
    draws=[]
    for step in range(50):
        sel=rng.integers(len(f),size=(200,len(f)))
        reps=totals[sel].sum(1)
        draws.append(reps[:,:-1]/reps[:,-1:])
    lo,hi=np.quantile(np.vstack(draws),[.025,.975],axis=0)
    return [dict(n=len(v),families=len(f),metric=m,count=int(v[:,i].sum()),value=v[:,i].mean(),lo=lo[i],hi=hi[i]) for i,m in enumerate(cols)]
def score(b,k):
    hit=lambda col,y:b[col].sub(b[y]).abs().le(k).astype(int)
    l0=hit('cvlinear','mature')
    l1=hit('cvlinear','up')
    d0=hit('cvdeep','mature')
    d1=hit('cvdeep','up')
    anysite=lambda col:np.array([int(any(abs(j-int(p))<=k for p in ps.split(','))) for j,ps in zip(b[col],b.sites)])
    dist=b.up.sub(b.mature).abs()
    return calc(b,dict(R2_linear=l0,R2_deep=d0,up_linear=l1,up_deep=d1,
        support_linear=hit('cvlinear','best'),support_deep=hit('cvdeep','best'),
        any_linear=anysite('cvlinear'),any_deep=anysite('cvdeep'),
        ref_agree=dist.le(k),incompatible=dist.gt(2*k),newEarlier=b.up<b.mature-k,newLater=b.up>b.mature+k,
        shift_linear=l0-l1,shift_deep=d0-d1,model_R2=d0-l0,model_up=d1-l1,
        flip_ref_lin=abs(l0-l1),flip_ref_deep=abs(d0-d1),flip_model_R2=abs(l0-d0),flip_model_up=abs(l1-d1),
        flip_diff_lin_R2=abs(l0-l1)-abs(l0-d0),flip_diff_lin_up=abs(l0-l1)-abs(l1-d1),
        twice_flip_difference=abs(l0-l1)+abs(d0-d1)-abs(l0-d0)-abs(l1-d1),
        ref_both=l0*l1,original_only=l0*(1-l1),new_only=(1-l0)*l1))
if __name__=='__main__':
    d=folds()
    o=[]
    for el,q in d.groupby('element'):
        for key,s in [('all',q),('eligible',q[q.eval_ok])]:
            for k in [0,2]:
                a=s.cvlinear.sub(s.mature).abs().le(k).astype(int)
                b=s.cvdeep.sub(s.mature).abs().le(k).astype(int)
                o.extend([dict(el=el,subset=key,tol=k,**r) for r in calc(s,dict(linear=a,deep=b,delta=a-b))])
    t=pd.DataFrame(o)
    t.to_csv(OUT/'eval_ok.tsv',sep='\t',index=False,float_format='%.7f')
    print(t.query("subset=='eligible' and tol==2").round(4).to_string(index=False))
    d=read(OUT/'reference_pairs.tsv')
    rows=[]
    for (panel,sp,el),g in d.groupby(['panel','species','element']):
        a=g[g.active]
        groups=[('primary',a),('all',g),('one',a[a.n==1]),('multi',a[a.n>1]),('ms',a[a.ms_benchmark])]
        if sp=='human':
            mask=a.sources.str.contains('ICP55')
            groups.extend([('ICP55',a[mask]),('other',a[~mask]),('shared',a[mask & a.up_src.str.contains('070326')])])
        for code,f in groups:
            if f.empty:continue
            for k in [2,0]:
                rows.extend([dict(panel=panel,sp=sp,el=el,subset=code,tol=k,**r) for r in score(f,k)])
    t=pd.DataFrame(rows)
    t.to_csv(OUT/'reference_results.tsv',sep='\t',index=False,float_format='%.7f')
    print(t.query("subset in ['primary','shared','other'] and tol==2").pivot(index='metric',columns=['panel','sp','el','subset'],values='count').to_string())
