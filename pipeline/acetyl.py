"""Stress-test the earlier X5 follow-up. The binary joint endpoint is descriptive at a fixed 0.5."""
from paired import *
import sys
sys.path.insert(0,str(OUT.parent))
from checks import local_control, motif, score_at, PLASTID
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata

def boot_auc(g,a,b):
    y=g.label.eq("acetyl").to_numpy()
    _,k=np.unique(g.family,return_inverse=True)
    rng=np.random.default_rng(20261218)
    nf=k.max()+1
    ix=rng.integers(nf,size=(4000,nf))
    weights=np.zeros((4000,nf),dtype=np.float32)
    np.add.at(weights,(np.arange(len(ix))[:,None],ix),1)
    w=weights[:,k]
    def res(score):
        p,q=np.asarray(score)[y],np.asarray(score)[~y]
        wins=(p[:,None]>q).astype(float)+.5*(p[:,None]==q)
        assert abs(wins.mean()-roc_auc_score(y,score))<1e-8
        denom=w[:,y].sum(1)*w[:,~y].sum(1)
        return wins.mean(),((w[:,y]@wins)*w[:,~y]).sum(1)/np.where(denom==0,np.nan,denom)
    x,v=res(a)
    z,u=res(b)
    lo,hi=np.nanquantile(v-u,[.025,.975])
    return dict(n=len(g),families=nf,x=x,other=z,delta=x-z,lo=lo,hi=hi)

x=read('reports/X5_20261210/scores.tsv').query("tier_P and element=='cTP'").merge(
    read(R/'candidates/candidates.tsv')[['cid','sha','seq','tier_P','tier_S']].rename(columns={'tier_P':'eligible'}),on=['cid','sha'],validate='1:1').query('eligible')
x=x.merge(read(R/'predictions/predictions.tsv')[['cid','sha','pred_mature','tp_mature','tp_class']],on=['cid','sha'],validate='1:1')
z=pd.read_json(OUT/'deepmat.jsonl',lines=True).iloc[261:].rename(columns={'name':'sha'})
x=x.merge(z[['sha','pred_class','prefix_ones']],validate='1:1')
assert len(x)==357
x['dm']=x.prefix_ones+1
local,best=local_control()
assert best==.3
x['x1']=score_at(x,'pred_mature')
x['local_obs']=local.predict_proba(motif(x,'p'))[:,1]
x['local_pred']=local.predict_proba(motif(x,'pred_mature'))[:,1]
x['strictX5']=~x.sha.isin(homology("train5",30))
x['correct']=x.label.eq("acetyl").eq(x.x1>=.5)
x['pos']=(x.p-x.pred_mature).abs()
x['ac']=x.label.eq("acetyl")
rows=[]
def append(d,a,b,panel,kind):
    if d.ac.sum()<3 or (~d.ac).sum()<3:return
    rows.append(dict(panel=panel,comparison=kind,**boot_auc(d,a,b)))
for lab,g in [('all',x),('noX5relative',x[x.strictX5]),('noX1relative',x[x.tier_S]),
            ('neither',x[x.tier_S & x.strictX5]),('unmixed',x[x.n_acetyl*x.n_free==0])]+[
            (tag+sp,x[x.species.eq(sp) if tag=='only_' else x.species.ne(sp)]) for sp in x.species.unique() for tag in ['omit_','only_']]:
    append(g,g.ours,g.local_obs,lab,'obs_vs_local')
    append(g,g.x1,g.local_pred,lab,'pred_vs_local')
    append(g,g.x1,g.ours,lab,'pred_vs_obs')
for name,sub,col in [('TargetP',x[x.tp_class.isin(PLASTID)&x.tp_mature.notna()],'tp_mature'),
               ('DeepMaT',x[x.pred_class.isin(PLASTID)&x.dm.gt(1)],'dm')]:
    alt=score_at(sub,col)
    append(sub,sub.x1,alt,name,'X1_vs_alternative_same_X5')
    for tol in [0,2]:
        u=sub.correct & (sub.pos<=tol)
        v=((sub.p-sub[col]).abs()<=tol) & sub.ac.eq(alt>=.5)
        print(name,tol,contrast(sub,u,v))
        rows.append(dict(panel=name,comparison='joint_'+str(tol),**contrast(sub,u,v)))
for tol in [0,2]:
    u=x.correct & (x.pos<=tol)
    v=x.ac.eq(x.local_pred>=.5) & (x.pos<=tol)
    print('all',tol,contrast(x,u,v))
    rows.append(dict(panel='all',comparison='joint_'+str(tol),**contrast(x,u,v)))
a=pd.DataFrame(rows)
a.to_csv(OUT/'acetyl.tsv',index=False,sep='\t',float_format='%.7f')
print(a.iloc[:,:9].round(4).to_string(index=False))
