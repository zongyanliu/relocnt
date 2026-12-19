"""Reference sensitivity for one-based position predictions. Python 3, standard library only."""
import argparse, csv, itertools, pathlib, math
HERE=pathlib.Path(__file__).resolve().parent
KEYS=('protein','family','element','species','refA','refB')

def load(path):
    with path.open(encoding='utf8') as f:
        reader=csv.DictReader(f,delimiter='\t')
        assert tuple(reader.fieldnames[:6])==KEYS
        rows=list(reader)
        models=reader.fieldnames[6:]
    assert models and rows and len({r['protein'] for r in rows})==len(rows)
    for r in rows:
        for m in list(KEYS[4:])+models:
            if not r[m] and m in models:
                r[m]=None
            else:
                r[m]=int(r[m])
                assert r[m]>0
    return models,rows

def scores(models,data,k):
    def hit(r,m,j):
        return int(r[m] is not None and abs(r[m]-r[j])<=k)
    n=len(data)
    out={'n':n,'families':len({r['family'] for r in data}),
         'disjoint':sum(abs(r['refA']-r['refB'])>2*k for r in data)}
    flags={m:[(hit(r,m,'refA'),hit(r,m,'refB')) for r in data] for m in models}
    for m,ab in flags.items():
        out[m+'_A']=sum(a for a,b in ab)
        out[m+'_B']=sum(b for a,b in ab)
        out[m+'_lost']=sum(a>b for a,b in ab)
        out[m+'_gained']=sum(a<b for a,b in ab)
        out[m+'_switched']=sum(a!=b for a,b in ab)
        out[m+'_both']=sum(a*b for a,b in ab)
    for x,y in itertools.combinations(models,2):
        prefix=x+'-minus-'+y
        diffs=[(a-c,b-d) for (a,b),(c,d) in zip(flags[x],flags[y])]
        out[prefix+'_changeModelA']=sum(a!=0 for a,b in diffs)
        out[prefix+'_changeModelB']=sum(b!=0 for a,b in diffs)
        # Same reference for both tools on each row. Bounds allow A or B for each row.
        out[prefix+'_min']=sum(map(min,diffs))
        out[prefix+'_max']=sum(map(max,diffs))
    return out

def run(path):
    models,rows=load(path)
    for el in ['all']+sorted({r['element'] for r in rows}):
        data=[r for r in rows if el=='all' or r['element']==el]
        for k in [2,0]:
            yield {'panel':path.stem,'element':el,'tolerance':k,**scores(models,data,k)}

def tests():
    # At a separation of four the +/-2 windows still overlap, at five they do not.
    toy=[dict(family='u',refA=10,refB=14,x=12,y=10),dict(family='v',refA=10,refB=15,x=None,y=15)]
    r=scores(['x','y'],toy,2)
    assert (r['disjoint'],r['x_both'],r['y_switched'])==(1,1,2)
    assert (r['x-minus-y_min'],r['x-minus-y_max'])==(-1,1)
    for x,y in itertools.combinations(['linear','deep','DeepMaT','TargetP'],2):
        models,rows=load(HERE/'paired.tsv')
        assert len(rows)==498
        s=scores(models,rows,2)
        assert [s[t] for t in ('disjoint','linear_A','linear_B','linear_switched','deep_switched','DeepMaT_switched','TargetP_switched')]==[125,368,331,93,99,86,78]
        short=rows[:10]
        vals=[sum(int(r[x] is not None and abs(r[x]-r[j])<=2)-int(r[y] is not None and abs(r[y]-r[j])<=2) for r,j in zip(short,ix))
              for ix in itertools.product(['refA','refB'],repeat=len(short))]
        res=scores(models,short,2)
        assert (min(vals),max(vals))==(res[x+'-minus-'+y+'_min'],res[x+'-minus-'+y+'_max'])
    _,ext=load(HERE/'external.tsv')
    assert not {r['protein'] for r in rows} & {r['protein'] for r in ext}
    assert len(ext)==865
    assert [v['disjoint'] for v in run(HERE/'external.tsv') if v['tolerance']==2]==[145,8,137]
    print('Checks passed for boundaries, missing outputs, counts, overlap and paired differences.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs',nargs='*',type=pathlib.Path)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    if args.check:tests()
    else:
        import sys
        result=[row for p in (args.inputs or [HERE/'paired.tsv',HERE/'external.tsv']) for row in run(p)]
        writer=csv.DictWriter(sys.stdout,fieldnames=result[0].keys(),delimiter='\t',lineterminator='\n')
        writer.writeheader()
        writer.writerows(result)
