"""Per-offset sensitivity with intervals, for the Fig. 2b redraw.

offset_ablation.py gave the headline counts. This keeps the per-protein indicator of
"zeroing this offset moved the top-1 call", so the peak can carry a family-clustered
bootstrap interval instead of being one unqualified integer.

Run in study/.
"""
import numpy as np
import pandas as pd
import homology_recheck as H
import offset_ablation as A

RNG = np.random.default_rng(20261221)


def main():
    z, lens = H.panel()
    keys = list(z.key)
    w = np.load(A.ISMB / 'head15.npz')['weights'][:, 0]
    X, L = A.load(keys)
    base = A.predict(X, L, w)
    assert int((base == z.linear.to_numpy()).sum()) == len(z)

    fam = z.family.to_numpy()
    uniq = pd.unique(fam)
    idx = {f: np.where(fam == f)[0] for f in uniq}
    draws_i = RNG.integers(0, len(uniq), size=(10000, len(uniq)))

    rows, moved_cols = [], {}
    for k in range(A.W):
        w2 = w.copy()
        w2[:, :, k] = 0
        mv = (A.predict(X, L, w2) != base).astype(float)
        moved_cols[k - A.PAD] = mv
        per_fam = np.array([mv[idx[f]].sum() for f in uniq])
        size = np.array([len(idx[f]) for f in uniq], float)
        s = per_fam[draws_i].sum(1) / size[draws_i].sum(1)
        lo, hi = np.quantile(s, [.025, .975])
        rows.append(dict(offset=k - A.PAD, moved=int(mv.sum()), n=len(z),
                         rate=mv.mean(), lo=lo, hi=hi))
        print(f'  offset {k - A.PAD:+3d}  moved {int(mv.sum()):3d}/{len(z)}  '
              f'[{lo * len(z):5.1f}, {hi * len(z):5.1f}]')

    t = pd.DataFrame(rows)
    t.to_csv('results/offset_sensitivity.tsv', sep='\t', index=False,
             float_format='%.6f')
    peak = t.loc[t.moved.idxmax()]
    others = t[t.offset != peak.offset]
    print(f'\npeak offset {int(peak.offset):+d}: {int(peak.moved)} moved, '
          f'interval [{peak.lo * len(z):.1f}, {peak.hi * len(z):.1f}]')
    print(f'other offsets: median {others.moved.median():.0f}, '
          f'max {int(others.moved.max())}, '
          f'highest other interval top {others.hi.max() * len(z):.1f}')
    print('peak lower bound clears every other offset point estimate:',
          bool(peak.lo * len(z) > others.moved.max()))


if __name__ == '__main__':
    main()
