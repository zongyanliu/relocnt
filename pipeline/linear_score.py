from paired import *
d=dataset()
out=[]
for width in [1,15]:
    saved=np.load(OUT/f'linear{width}.npz')
    indices=pd.Index(saved['ids']).get_indexer(d.sha)
    assert (indices>=0).all()
    d['linear']=np.mean(saved['pb'],0)[indices].argmax(1)+1
    for el,g in d.groupby("element"):
        for label,q in [('all',g),('dual30',g[g.far]),('noICP55',g[~g.datasets.str.contains('070326')]),('DMnoPos',g[g.prefix_ones==0]),('emitted',g[g.prefix_ones>0]),('neitherClass',g[~g.D&~g['T']])]:
            for k in [0,2]:
                out.append(dict(el=el,width=width,panel=label,tol=k,**contrast(q,(q.pred_mature-q.mature).abs()<=k,(q.linear-q.mature).abs()<=k)))
t=pd.DataFrame(out)
t.to_csv(OUT/'linear.tsv',sep='\t',index=False,float_format='%.7f')
print(t[t.tol.eq(2)].round(4).to_string(index=False))
