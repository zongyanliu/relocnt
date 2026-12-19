"""Rebuild previously released observation sets without opening any new holdout."""
from paired import *
from collections import Counter,defaultdict

def reload_refs():
    z=[]
    for label in ['X1b','X8']:
        isx=label=='X1b'
        root=R/'labels' if isx else Path('reports/X8_20261210/test')
        pre='x1b_' if isx else ''
        datasets=json.loads((root/(pre+'gate_p.json')).read_text())['datasets']
        if isx:
            rows=read(R/'candidates/candidates.tsv').merge(read(root/'x1b_labels.tsv'),on=['cid','species'],validate='1:1').rename(columns={'mature':'up'})
            fields=['species','acc','sha','element','up','n_psm','mature_most_psm','n_sites']
        else:
            rows=read(root/'sites.tsv').assign(species='arabidopsis').rename(columns={'p':'up'})
            fields=['species','acc','sha','element','up','n_psm']
        rows=rows[fields].copy()
        limit=200 if isx else 120
        cant=defaultdict(lambda:defaultdict(Counter))
        for name,v in datasets.items():
            if not v['feasible' if isx else 'passed']:continue
            sp=v['species'] if isx else 'arabidopsis'
            path=root/(pre+'parse_'+name+'.tsv')
            for r in read(path).itertuples():
                if 10<=r.p<=limit:cant[sp,r.acc][r.p][name]+=r.n_psm
        for row in rows.itertuples():
            s={p:cnt for p,cnt in cant[row.species,row.acc].items() if sum(cnt.values())>=2}
            assert min(s)==row.up and sum(s[row.up].values())==row.n_psm
            best=min(s,key=lambda p:(-sum(s[p].values()),p))
            if isx:assert best==row.mature_most_psm and row.n_sites==len(s)
            z.append(dict(panel=label,species=row.species,acc=row.acc,sha=row.sha,element=row.element,limit=limit,
                          up=row.up,best=best,sites=','.join(map(str,sorted(s))),n=len(s),up_src=','.join(sorted(s[row.up])),
                          support=json.dumps(s,sort_keys=True,separators=(',',':'))))
    df=pd.DataFrame(z)
    print('recreated',df.groupby(['panel','element']).size().to_dict())
    for _,g in df.groupby(['panel','sha']):
        assert g[['up','element','best','sites']].drop_duplicates().shape[0]==1
    return df.drop_duplicates(['panel','sha'])
def folds():
    cv=read(OUT/'outoffold.tsv')
    p=read('data/processed/r2_splits/pool.tsv').query('boundary')
    assert all(hashlib.sha256(x.seq.encode()).hexdigest()==x.sha for x in p.itertuples())
    assert len(cv)==len(p)==6040
    d=cv.merge(p[['sha','id','element','mature','ms_benchmark','family','sources','eval_ok']],validate='1:1')
    assert len(d)==6040 and not d.sha.duplicated().any()
    assignments=read('data/processed/r2_splits/folds.tsv')
    assert len(assignments.query("role=='test'").merge(d,on=['fold','id'],validate='1:1'))==len(d)
    assert assignments.merge(p[['id','family']]).groupby(['fold','family']).role.nunique().max()==1
    return d
if __name__=='__main__':
    refs=reload_refs()
    d=folds()
    pairs=d.merge(refs,on=['sha','element'],validate='1:m')
    pairs['common']=pairs.mature.between(10,pairs.limit)
    pairs['active']=pairs.common & pairs.eval_ok
    pairs.to_csv(OUT/'reference_pairs.tsv',sep='\t',index=False)
    print(pairs.groupby(['species','panel','element']).active.agg(['size','sum']))
    print('cross panels duplicates',pairs.sha.duplicated().sum())
    print('eligible',d.groupby(['element','eval_ok']).size())
