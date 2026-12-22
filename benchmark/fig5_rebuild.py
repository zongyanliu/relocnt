"""Rebuilds the Fig. 5 architecture ablation as a controlled comparison.

Four prediction layers over identical frozen ESM-C features, identical family-disjoint
split, identical three seeds:
  w1          width-1 linear readout            (reloc_review_20261218/ismb/linear1.npz)
  linear      width-15 linear readout, released (linear15.npz / head15.npz)
  deep_match  R2Net, boundary head only, linear.py's protocol  (deep_matched.npz)
and, for the record, the column the manuscript previously used:
  deep        R2Net from models/x1_final_2026-12-09, MULTI-TASK, different protocol

Run in study/.
"""
import os
import pathlib
import numpy as np
import pandas as pd
import homology_recheck as H

ISMB = pathlib.Path(os.environ.get('NTERMSET_PREDICTIONS', 'predictions'))
SRC = {'w1': 'linear1.npz', 'w15': 'linear15.npz', 'deep_match': 'deep_matched.npz'}


def predictions(npz):
    z = np.load(ISMB / npz, allow_pickle=True)
    ids = [str(i)[:16] for i in z['ids']]
    assert len(set(ids)) == len(ids)
    pb = z['pb'].astype(np.float64).mean(axis=0)
    return dict(zip(ids, pb.argmax(axis=1) + 1))


def main():
    z, lens = H.panel()
    p = {k: predictions(v) for k, v in SRC.items()}
    assert all(p['w15'][k] == v for k, v in zip(z.key, z.linear)), 'convention mismatch'
    z = z.assign(**{k: [p[k][kk] for kk in z.key] for k in SRC})

    cols = ['w1', 'w15', 'deep_match', 'deep']
    rows = []
    for r in (0, 2):
        for m in cols:
            rows.append(dict(radius=r, method=m, n=len(z),
                             hits=sum(H.hit(q, y, lens[k], r)
                                      for k, q, y in zip(z.key, z[m], z.pos))))
    t = pd.DataFrame(rows)
    t['rate'] = t.hits / t.n
    t.to_csv('results/fig5_counts.tsv', sep='\t', index=False, float_format='%.6f')
    print(t.pivot(index='method', columns='radius', values='hits')
           .reindex(cols).rename(columns={0: 'exact', 2: 'within2'}).to_string())

    pairs = [('w15', 'w1'), ('w15', 'deep_match'), ('w15', 'deep'),
             ('deep_match', 'deep'), ('deep_match', 'w1')]
    out = [H.contrast(z, lens, a, b, r, 'all') for r in (0, 2) for a, b in pairs]
    g = pd.DataFrame(out)
    g.to_csv('results/fig5_paired.tsv', sep='\t', index=False, float_format='%.6f')
    show = g[['radius', 'a', 'b', 'hits_a', 'hits_b', 'win', 'loss', 'delta', 'lo', 'hi']].copy()
    for c in ('delta', 'lo', 'hi'):
        show[c] = (show[c] * 100).round(2)
    print('\npaired, family-clustered bootstrap, 166 proteins / 145 clusters')
    print(show.to_string(index=False))


if __name__ == '__main__':
    main()
