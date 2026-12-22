"""Hypothesis A, as specified in specs/A_score_vs_multiplicity.md BEFORE computing.

Does the released readout's top-1 score separate precursors with one recorded
experimental start from precursors with several?

Run in study/.
"""
import os
import pathlib
import numpy as np
import pandas as pd
import homology_recheck as H

ISMB = pathlib.Path(os.environ.get('NTERMSET_PREDICTIONS', 'predictions'))
SEED = 20261221


def scores():
    d = np.load(ISMB / 'linear15.npz', allow_pickle=True)
    ids = [str(i)[:16] for i in d['ids']]
    pb = d['pb'].astype(np.float64).mean(axis=0)
    return dict(zip(ids, pb.max(axis=1))), dict(zip(ids, pb.argmax(axis=1) + 1))


def gate_S(z, lens):
    """The score must reproduce the archived Fig. 2c table exactly."""
    rows = []
    for lo, hi in [(-1, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 2)]:
        g = z[(z.score > lo) & (z.score <= hi)] if lo >= 0 else z[z.score <= hi]
        rows.append((len(g),
                     sum(H.hit(p, y, lens[k], 0) for k, p, y in zip(g.key, g.linear, g.pos)),
                     sum(H.hit(p, y, lens[k], 2) for k, p, y in zip(g.key, g.linear, g.pos))))
    got = pd.DataFrame(rows, columns=['n', 'exact', 'near'])
    ref = pd.read_table('results/recheck_reliability.tsv')[['n', 'exact', 'near']]
    return got.equals(ref)


def bootstrap(z):
    """Difference in mean score, single minus multi, resampling family clusters."""
    fam = z.family.to_numpy()
    uniq = pd.unique(fam)
    single = (z.nsite == 1).to_numpy()
    s = z.score.to_numpy()
    sum_s = np.array([s[(fam == f) & single].sum() for f in uniq])
    cnt_s = np.array([((fam == f) & single).sum() for f in uniq], float)
    sum_m = np.array([s[(fam == f) & ~single].sum() for f in uniq])
    cnt_m = np.array([((fam == f) & ~single).sum() for f in uniq], float)

    rng = np.random.default_rng(SEED)
    draws, degenerate = [], 0
    for _ in range(20):
        i = rng.integers(0, len(uniq), size=(500, len(uniq)))
        cs, cm = cnt_s[i].sum(1), cnt_m[i].sum(1)
        ok = (cs > 0) & (cm > 0)
        degenerate += int((~ok).sum())
        draws.append(sum_s[i].sum(1)[ok] / cs[ok] - sum_m[i].sum(1)[ok] / cm[ok])
    return np.concatenate(draws), degenerate


def main():
    z, lens = H.panel()
    sc, pr = scores()
    z = z.assign(score=[sc[k] for k in z.key])
    assert all(pr[k] == v for k, v in zip(z.key, z.linear)), 'argmax mismatch'
    print('GATE S (score reproduces Fig. 2c):', gate_S(z, lens))

    z = z.assign(nsite=[len([x for x in str(v).replace(' ', '').split(',') if x])
                        for v in z.sites])
    assert z.nsite.min() >= 1
    assert all(r.pos in [int(x) for x in str(r.sites).replace(' ', '').split(',') if x]
               for r in z.itertuples()), 'reference site not among the recorded sites'

    single = z.nsite == 1
    print(f'\nsingle-start {int(single.sum())}   multi-start {int((~single).sum())}'
          f'   families {z.family.nunique()}')
    for name, g in [('single', z[single]), ('multi', z[~single])]:
        print(f'  {name:<7} n={len(g):3d}  mean {g.score.mean():.4f}  '
              f'median {g.score.median():.4f}')

    draws, degenerate = bootstrap(z)
    point = z.score[single].mean() - z.score[~single].mean()
    lo, hi = np.quantile(draws, [.025, .975])
    print(f'\nPRIMARY  mean(single) - mean(multi) = {point:+.4f}  '
          f'95% family-clustered [{lo:+.4f}, {hi:+.4f}]')
    print(f'  resamples used {len(draws)}, discarded as degenerate {degenerate}')
    met = (lo > 0) and (point > 0)
    print(f'\nGATE A: {"MET" if met else "NOT MET"}')

    pd.DataFrame([dict(n_single=int(single.sum()), n_multi=int((~single).sum()),
                       mean_single=z.score[single].mean(),
                       mean_multi=z.score[~single].mean(),
                       delta=point, lo=lo, hi=hi, met=met)]
                 ).to_csv('results/hypothesis_A.tsv', sep='\t', index=False,
                          float_format='%.6f')


if __name__ == '__main__':
    main()
