"""The full prediction-layer ladder: what is capacity worth, and what is the encoder worth?

Every row shares the training pool, the family-disjoint split, the three seeds, the AdamW
settings, the 40-epoch cap and patience 3 (reloc_review_20261218/ismb/linear.py and
controls.py). Rows differ only in the input representation and the prediction layer.

Run in study/.
"""
import os
import pathlib
import numpy as np
import pandas as pd
import homology_recheck as H

ISMB = pathlib.Path(os.environ.get('NTERMSET_PREDICTIONS', 'predictions'))
LADDER = [
    ('one-hot, width 15',        'sequence.npz',     315,      'one-hot'),
    ('one-hot + position prior', 'seqpos.npz',       515,      'one-hot'),
    ('ESM-C, width 1',           'linear1.npz',      1152,     'ESM-C'),
    ('ESM-C, width 15 (release)', 'linear15.npz',    17280,    'ESM-C'),
    ('ESM-C, deep decoder',      'deep_matched.npz', 11000000, 'ESM-C'),
    ('ESM-C, deep, gentler budget', 'deep_tuned.npz', 11000000, 'ESM-C'),
]


def pred(f):
    d = np.load(ISMB / f, allow_pickle=True)
    ids = [str(i)[:16] for i in d['ids']]
    return dict(zip(ids, d['pb'].astype(np.float64).mean(0).argmax(1) + 1))


def main():
    z, lens = H.panel()
    cols = {}
    for name, f, params, feat in LADDER:
        p = pred(f)
        cols[f] = [p[k] for k in z.key]
    z = z.assign(**cols)

    rows = []
    for name, f, params, feat in LADDER:
        rows.append(dict(layer=name, features=feat, params=params,
                         exact=sum(H.hit(a, y, lens[k], 0) for k, a, y in zip(z.key, z[f], z.pos)),
                         within2=sum(H.hit(a, y, lens[k], 2) for k, a, y in zip(z.key, z[f], z.pos))))
    t = pd.DataFrame(rows)
    t.to_csv('results/ablation_full.tsv', sep='\t', index=False)
    print(t.to_string(index=False))

    print('\npaired against the release (ESM-C, width 15), exact match')
    out = []
    for name, f, params, feat in LADDER:
        if f == 'linear15.npz':
            continue
        c = H.contrast(z, lens, 'linear15.npz', f, 0, name)
        out.append(dict(vs=name, hits_a=c['hits_a'], hits_b=c['hits_b'],
                        win=c['win'], loss=c['loss'],
                        delta=round(c['delta'] * 100, 2),
                        lo=round(c['lo'] * 100, 2), hi=round(c['hi'] * 100, 2),
                        excludes_zero=c['lo'] > 0 or c['hi'] < 0))
    g = pd.DataFrame(out)
    g.to_csv('results/ablation_full_paired.tsv', sep='\t', index=False)
    print(g.to_string(index=False))


if __name__ == '__main__':
    main()
