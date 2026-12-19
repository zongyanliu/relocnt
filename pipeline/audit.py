"""Independent row-wise audit of headline counts, reseeded family intervals and simple controls."""
import csv,hashlib,json,collections
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
P=Path("reports/X1_external_20261209")
def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f,delimiter="\t"))
def inside(site,label,k=2):
    return bool(site) and abs(int(float(site))-label)<=k
ref=json.loads((P/'endpoints_x1b.json').read_text())['inputs']
for key,name in [('labels_sha256','labels/x1b_labels.tsv'),('predictions_sha256','predictions/predictions.tsv')]:
    assert hashlib.sha256((P/name).read_bytes()).hexdigest()==ref[key]
truth={q['cid']:int(q['mature']) for q in rows(P/'labels/x1b_labels.tsv')}
dm={r['name']:r for r in map(json.loads,(D/'deepmat.jsonl').read_text().splitlines()) if len(r['name'])==64}
pred=[r for r in rows(P/'predictions/predictions.tsv') if r['tier_P']=='True' and r['cid'] in truth]
table=rows(D/'paired.tsv')
for el in ('cTP','mTP'):
    data=[p for p in pred if p['element']==el]
    fam=collections.defaultdict(list)
    for p in data:
        d=dm[p['sha']]
        y=truth[p['cid']]
        assert d['prefix_ones']==d['n_ones']
        fam[p['family']].append([int(inside(p['pred_mature'],y)),int(inside(d['prefix_ones']+1,y)),int(inside(p['tp_mature'],y)),int(inside(p['mf_mature'],y))])
    v=np.array([[len(x),*np.sum(x,0)] for x in fam.values()])
    print(el,len(fam),v.sum(0).tolist())
    boot=np.random.default_rng(2001).multinomial(len(v),np.full(len(v),1/len(v)),size=10000)@v
    for j,comp in enumerate(['DeepMaT','TargetP'],2):
        it=next(a for a in table if a['element']==el and a['comparator']==comp and a['metric']=='site' and a['tol']=='2' and a['panel']=='all')
        assert [int(it[k]) for k in ('n','x_hits','other_hits')]==list(v.sum(0)[[0,1,j]])
        ci=np.quantile((boot[:,1]-boot[:,j])/boot[:,0],[.025,.975])
        assert max(abs(ci-np.array([float(it['lo']),float(it['hi'])])))<.01
        print(comp,'CI from 10000 draws',ci)
print("Counts verified. All four re-estimated intervals agree within one percentage point.")
