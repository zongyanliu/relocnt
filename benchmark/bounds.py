"""Check reference bounds across all observed starts in the external panel, by enumeration."""
from score import HERE, load
import csv,itertools,sys
def calculate(data,extra,models,k):
    output=[]
    for m in models:
        low=high=0
        for r in data:
            starts,forced=extra[r['protein']]
            assert {r['refA'],r['refB']}<=starts
            other=forced if m=='forced' else r[m]
            diffs=[int(abs(r['linear']-p)<=k)-int(other is not None and abs(other-p)<=k) for p in starts]
            low+=min(diffs)
            high+=max(diffs)
        output.append((m,low,high))
    return output
def evaluate():
    models,data=load(HERE/'external.tsv')
    with open(HERE/'extra_sites.tsv',encoding='utf8') as f:
        extra={r['protein']:(set(map(int,r['sites'].split(','))),int(r['forced'])) for r in csv.DictReader(f,delimiter='\t')}
    assert set(extra)=={r['protein'] for r in data}
    for el in ['all','cTP','mTP']:
        g=[r for r in data if el=='all' or r['element']==el]
        for k in [2,0]:
            for m,lo,hi in calculate(g,extra,models[1:]+['forced'],k):
                yield [el,len(g),k,m,lo,hi]
if __name__=='__main__':
    result=list(evaluate())
    assert ['all',865,2,'forced',27,82] in result
    assert ['all',865,2,'deep',-20,8] in result
    assert ['all',865,0,'forced',2,111] in result
    writer=csv.writer(sys.stdout,delimiter='\t',lineterminator='\n')
    writer.writerow(['element','n','tolerance','linear_vs','min_hits_difference','max_hits_difference'])
    writer.writerows(result)
