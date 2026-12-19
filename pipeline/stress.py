from extra import panel,challenge
from paired import *
x=read(OUT/'extra_x1.tsv')
dv=pd.read_json(OUT/'extra_dm.jsonl',lines=True).rename(columns={'name':'sha'})
assert dv.n_ones.eq(dv.prefix_ones).all()
d=panel().merge(x,on='sha',validate='m:1').merge(dv[['sha','pred_class','n_ones']],on='sha',validate='m:1')
assert len(d)==802
d['dm']=d.n_ones+1
d['dm_class']=d.pred_class.map({'Other':'NEG','SP':'SP','CH':'cTP','TH':'cTP','MT':'mTP'})
d['tp_label']=d.tp_class.map({'OTHER':'NEG','SP':'SP','CH':'cTP','TH':'cTP','MT':'mTP'})
assert d.tp_label.notna().all()
e=d.query("panel=='E1'")
print("E1",e.groupby('element').size())
e1=[]
for model in ['x_class','dm_class','tp_label','deeploc']:
    c=e[model]
    print(model,c.eq(e.element).sum(),pd.crosstab(e.element,c))
    for el in ['cTP','mTP']:
        target=e.element.eq(el)
        e1.append(dict(method=model,el=el,n=len(c),n_target=target.sum(),truepos=(c.eq(el)&target).sum(),falsepos=(c.eq(el)&~target).sum(),correct=c.eq(e.element).sum()))
pd.DataFrame(e1).to_csv(OUT/'e1.tsv',sep='\t',index=False)
rows=[]
for (panel,el),g in d[d.panel.ne('E1')].groupby(['panel','element']):
    for alt,col,cls in [('DM','dm','dm_class'),('TP','tp_mature','tp_label')]:
        for lab,f in [('site',g),('joint',g),('cocall',g[(g.x_class==el)&(g[cls]==el)&g[col].gt(1)])]:
            if len(f)<2: continue
            for k in (0,2):
                a=(f.x_site-f.p).abs()<=k
                b=(f[col]-f.p).abs()<=k
                if lab=='joint':
                    a=a & f.x_class.eq(el)
                    b=b & f[cls].eq(el)
                rows.append(dict(panel=panel,el=el,comp=alt,test=lab,tol=k,**contrast(f,a,b)))
ref=Path('reports/DM1_20261218/frozen')
dm=pd.read_json(ref/'deepmat_ch261.jsonl',lines=True).rename(columns={'name':'acc'})
fam=read(ref/'ch30_cluster.tsv',names=['family','acc'],header=None)
q=challenge().merge(x,on='sha',validate='m:1').merge(dm[['acc','n_ones']],on='acc',validate='1:1').merge(fam,on='acc',validate='1:1')
assert len(q)==261
for lab,f in [('full',q),('unique',q.drop_duplicates('sha'))]:
    for tag,offset in [('A',1),('B',0)]:
        for k in (0,2):
            a=(f.x_site-(f.site+offset)).abs()<=k
            b=(f.n_ones+1-(f.site+offset)).abs()<=k
            rows.append(dict(panel='DM1',el='cTP',comp='DM',test=lab+'_'+tag,tol=k,**contrast(f,a,b)))
tab=pd.DataFrame(rows)
tab.to_csv(OUT/'stress.tsv',sep='\t',index=False,float_format='%.7f')
print(tab[tab.tol.eq(2)].round(4).to_string(index=False))
