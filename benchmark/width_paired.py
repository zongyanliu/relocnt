"""Task 1: the paired interval for width-1 vs width-15, the only fully controlled
step of the Fig. 5 ablation (same script, same split, same seeds, same early stopping;
reloc_review_20261218/ismb/linear.py, `for width in [1,15]`).

Run in study/.
"""
import os
import pathlib
import numpy as np
import pandas as pd
import homology_recheck as H

ISMB = pathlib.Path(os.environ.get('NTERMSET_PREDICTIONS', 'predictions'))


def predictions(npz):
    z = np.load(ISMB / npz, allow_pickle=True)
    ids = [str(i)[:16] for i in z['ids']]   # x1b keys are sha256(seq)[:16]
    assert len(set(ids)) == len(ids)
    pb = z['pb'].astype(np.float64).mean(axis=0)          # mean over the 3 seeds
    return dict(zip(ids, pb.argmax(axis=1) + 1)), dict(zip(ids, pb.max(axis=1)))


def main():
    z, lens = H.panel()
    w15, _ = predictions('linear15.npz')
    w1, s1 = predictions('linear1.npz')

    # the archived `linear` column must be reproducible from linear15.npz under this
    # convention, otherwise the width-1 column is not on the same footing
    got = np.array([w15[k] for k in z.key])
    agree = int((got == z.linear.to_numpy()).sum())
    print(f'width-15 argmax reproduces the archived linear column: {agree}/{len(z)}')
    assert agree == len(z), 'convention mismatch - do not trust the width-1 column'

    z = z.assign(w1=[w1[k] for k in z.key])
    for r in (0, 2):
        for m in ('linear', 'w1'):
            h = sum(H.hit(p, y, lens[k], r) for k, p, y in zip(z.key, z[m], z.pos))
            print(f'  radius {r}  {m:<7} {h}/{len(z)}')

    out = [H.contrast(z, lens, 'linear', 'w1', r, 'all') for r in (0, 2)]
    g = pd.DataFrame(out)
    g.to_csv('results/width_paired.tsv', sep='\t', index=False, float_format='%.6f')
    show = g[['radius', 'n', 'families', 'hits_a', 'hits_b', 'win', 'loss',
              'delta', 'lo', 'hi']].copy()
    for c in ('delta', 'lo', 'hi'):
        show[c] = (show[c] * 100).round(2)
    print('\nwidth 15 (a) vs width 1 (b), paired, family-clustered bootstrap')
    print(show.to_string(index=False))


if __name__ == '__main__':
    main()
