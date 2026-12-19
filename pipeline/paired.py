"""Read frozen X1, DeepMaT predictions, search results and assay records. No model selection."""
from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
R=Path('reports/X1_external_20261209')
read=pd.read_table

def homology(db,cut):
    columns='q s ident qa qb qlen sa sb slen e'.split()
    h=pd.concat([read(OUT/f'{db}.{ext}',header=None,names=columns) for ext in ['diamond','mmseqs']])
    return set(h.query("ident>=@cut and (qb-qa+1)>=0.5*qlen and (sb-sa+1)>=0.5*slen and e<=1e-5").q)

def dataset():
    d=read(R/'predictions/predictions.tsv').query('tier_P').merge(read(R/'labels/x1b_labels.tsv'),on=['cid','species'],validate='1:1')
    d=d.merge(read(R/'candidates/candidates.tsv')[['cid','sha','evidence']],on=['cid','sha'],validate='1:1')
    assert len(d)==865 and d.sha.is_unique
    z=pd.read_json(OUT/'deepmat.jsonl',lines=True)
    prev=pd.read_json('reports/DM1_20261218/frozen/deepmat_ch261.jsonl',lines=True)
    for key in ['name','length','pred_class','n_ones','prefix_ones','n_tags']:
        assert prev[key].equals(z[key].iloc[:len(prev)])
    assert z.n_ones.eq(z.prefix_ones).all() and z.n_tags.eq(200).all()
    z=z.iloc[len(prev):].rename(columns={'name':'sha'})
    assert set(z.sha)=={line[1:] for line in (OUT/'eval.fa').read_text().splitlines() if line.startswith('>')}
    d=d.merge(z[['sha','pred_class','prefix_ones']],validate='1:1')
    assert len(d)==865
    d['dm']=d.prefix_ones+1
    d['xclass']=d[['p_NEG','p_SP','p_mTP','p_cTP']].idxmax(axis=1).str.slice(2)
    d['X']=d.xclass==d.element
    d['D']=np.where(d.element=='cTP',d.pred_class.isin(['CH','TH']),d.pred_class=='MT') & d.prefix_ones.gt(0)
    d['T']=np.where(d.element=='cTP',d.tp_class.isin(['CH','TH']),d.tp_class=='MT') & d.tp_mature.notna()
    d['near']=d.sha.isin(homology('dm',90))
    d['far']=~d.sha.isin(homology('dm',30)) & d.tier_S
    return d

def contrast(d,a,b):
    a,b=np.asarray(a,dtype=int),np.asarray(b,dtype=int)
    delta=a-b
    labs,index=np.unique(d.family,return_inverse=True)
    count=np.bincount(index)
    sums=np.bincount(index,weights=delta)
    boot=np.random.default_rng(20261218).integers(len(labs),size=(4000,len(labs)))
    low,high=np.quantile(sums[boot].sum(1)/count[boot].sum(1),[.025,.975])
    return dict(n=len(a),families=len(labs),x_hits=a.sum(),other_hits=b.sum(),x_only=(delta==1).sum(),other_only=(delta==-1).sum(),x=a.mean(),other=b.mean(),delta=delta.mean(),lo=low,hi=high)

def compare(d):
    rows=[]
    for el,block in d.groupby("element"):
        for label,f in [('all',block),('dual90',block[~block.near]),('dual30',block[block.far]),
                    ('TPsubset',block[block['T']]),('coDM',block[block.D & block.X]),
                    ('dmCalled',block[block.D]),('coAll',block[block.X & block.D & block['T']]),
                    ('single',block[block.n_sites.eq(1)]),('multi',block[block.n_sites.gt(1)]),
                    ('direct',block[~block.evidence.str.fullmatch('RBH:[^;]+')])]+[
                    (tag+sp,block[block.species.eq(sp) if tag=='only_' else block.species.ne(sp)])
                    for sp in block.species.unique() for tag in ['only_','omit_']]:
            if len(f)<2:continue
            for comp,ref,call in [('DeepMaT',f.dm,f.D),('TargetP',f.tp_mature,f['T'])]:
                for k,kind in [(2,'site'),(1,'site'),(0,'site'),(2,'joint'),(0,'joint'),(2,'mostPSM'),(2,'offsetMinus'),(2,'offsetPlus')]:
                    if kind.startswith('offset') and comp!='DeepMaT':continue
                    y=f.mature_most_psm if kind=='mostPSM' else f.mature
                    offset={'offsetMinus':-1,'offsetPlus':1}.get(kind,0)
                    a=f.pred_mature.sub(y).abs()<=k
                    b=(ref+offset).sub(y).abs()<=k
                    if kind=='joint':
                        a=a & f.X
                        b=b & call
                    rows.append(dict(element=el,panel=label,comparator=comp,metric=kind,tol=k,**contrast(f,a,b)))
    return pd.DataFrame(rows)

if __name__=='__main__':
    data=dataset()
    table=compare(data)
    table.to_csv(OUT/'paired.tsv',sep='\t',index=False,float_format='%.7f')
    print(table.query("comparator=='DeepMaT' and panel in ['all','dual90','dual30','coDM','TPsubset','coAll','dmCalled','direct'] and tol==2 and metric=='site'").round(4).to_string(index=False))
    print(table.query("comparator=='DeepMaT' and panel=='all' and (metric!='site' or tol==0)").round(4).to_string(index=False))
