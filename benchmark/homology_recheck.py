"""Re-does the X1b homology exclusion against the linear readout's ACTUAL training set
(5,523 train + 517 validation = 6,040 sequences from r2_splits/pool.tsv, as
reloc_review_20261218/ismb/linear.py builds it), then recomputes the main table and the
Fig. 3 paired comparisons on the corrected panel.

The 2026-12-21 panel used a 'train' label in ../quarantine/pool.tsv that covers only 4,672
sequences; 2,278 of the 6,040 the readout really saw were never in it, and 403 of those are
absent from quarantine/pool.fa, so the stored alignments could not cover them. Hence a fresh
bidirectional DIAMOND + MMseqs2 run (ident >= 30, both-side coverage >= 50%, E <= 1e-5).

Run in study/.  Needs HOMO2 to point at the directory holding the fresh alignments.
"""
import os
import pathlib
import numpy as np
import pandas as pd
from scipy.stats import beta
from Bio import SeqIO

H = pathlib.Path(os.environ.get('HOMO2', '/tmp/claude-7256/s/199080042550/scratchpad/homo2'))
COLS = 'q s ident qa qb qlen sa sb slen e'.split()
METHODS = ['linear', 'deep', 'top1', 'DeepMaT', 'TargetP']
PAIRS = [('linear', 'DeepMaT'), ('linear', 'TargetP'), ('linear', 'deep'), ('linear', 'top1')]
read = pd.read_table


def excluded():
    """X1b proteins homologous to anything the readout trained on, either direction."""
    out = set()
    for mode in ('forward', 'reverse'):
        for tool in ('dm', 'mm'):
            z = read(H / f'{mode}.{tool}', header=None, names=COLS)
            z = z[(z.ident >= 30) & (z.e <= 1e-5)
                  & (2 * ((z.qb - z.qa).abs() + 1) >= z.qlen)
                  & (2 * ((z.sb - z.sa).abs() + 1) >= z.slen)]
            out |= set(z.q if mode == 'forward' else z.s)
    train = {''.join(b.splitlines()[1:]).strip()
             for b in (H / 'train6040.fa').read_text().strip().split('>')[1:]}
    for b in (H / 'x1b.fa').read_text().strip().split('>')[1:]:
        lines = b.splitlines()
        if ''.join(lines[1:]).strip() in train:
            out.add(lines[0].strip())
    return out


def panel():
    x = read('results/x1.tsv').query('level==90 and method=="score"')
    q = read('history/x1b.tsv')
    lens = {r.id: len(r.seq) for r in SeqIO.parse('history/x1b.fa', 'fasta')}
    z = x[['key', 'pos', 'top1', 'span']].merge(q, left_on='key', right_on='protein',
                                                validate='1:1')
    assert len(z) == 388 and (z.pos == z.refA).all()
    return z[~z.key.isin(excluded())].reset_index(drop=True), lens


def hit(pred, truth, length, radius):
    if pd.isnull(pred):
        return 0
    return int(max(2, int(pred) - radius) <= truth <= min(length, int(pred) + radius))


def contrast(sub, lens, a, b, radius, label):
    ha = np.array([hit(p, y, lens[k], radius) for k, p, y in zip(sub.key, sub[a], sub.pos)])
    hb = np.array([hit(p, y, lens[k], radius) for k, p, y in zip(sub.key, sub[b], sub.pos)])
    n = len(sub)
    win = int(((ha == 1) & (hb == 0)).sum())
    loss = int(((ha == 0) & (hb == 1)).sum())
    M = pd.DataFrame(dict(n=1, a=ha, b=hb)).groupby(sub.family.to_numpy()).sum().to_numpy(float)
    rng = np.random.default_rng(20261221)
    draws = np.concatenate([
        (lambda t: (t[1] - t[2]) / t[0])(
            M[rng.integers(0, len(M), size=(500, len(M)))].sum(axis=1).T)
        for _ in range(20)])
    lo, hi = np.quantile(draws, [.025, .975])
    cp_lo = 0 if win == 0 else beta.ppf(.0125, win, n - win + 1)
    cp_hi = 1 if win == n else beta.ppf(.9875, win + 1, n - win)
    dp_lo = 0 if loss == 0 else beta.ppf(.0125, loss, n - loss + 1)
    dp_hi = 1 if loss == n else beta.ppf(.9875, loss + 1, n - loss)
    return dict(subset=label, radius=radius, a=a, b=b, n=n, families=len(M),
                hits_a=int(ha.sum()), hits_b=int(hb.sum()),
                rate_a=ha.mean(), rate_b=hb.mean(), win=win, loss=loss,
                delta=(win - loss) / n, lo=lo, hi=hi,
                cp_lo=cp_lo - dp_hi, cp_hi=cp_hi - dp_lo)


def main():
    z, lens = panel()
    print(f'eligible panel: {len(z)} proteins, {z.family.nunique()} sequence clusters')
    print('by organelle:', z.element.value_counts().to_dict())
    print('by species:  ', z.species.value_counts().to_dict(), '\n')

    rows = []
    answered = {m: z[m].notna() for m in METHODS}
    common = answered['DeepMaT'] & answered['TargetP']
    for label, sub in [('all', z), ('common', z[common])]:
        for radius in (0, 2):
            for m in METHODS:
                rows.append(dict(subset=label, radius=radius, method=m, n=len(sub),
                                 reported=int(sub[m].count()),
                                 hits=sum(hit(p, y, lens[k], radius)
                                          for k, p, y in zip(sub.key, sub[m], sub.pos))))
    t = pd.DataFrame(rows)
    t['rate'] = t.hits / t.n
    t.to_csv('results/recheck_counts.tsv', sep='\t', index=False, float_format='%.6f')
    print('reported positions:', {m: int(v.sum()) for m, v in answered.items()})
    print(f'common subset: {int(common.sum())} of {len(z)} '
          f'({z[common].family.nunique()} clusters)')
    for label in ('all', 'common'):
        for radius in (0, 2):
            w = t.query('subset==@label and radius==@radius')
            print(f"{label:>7} {'exact' if radius == 0 else '+-2':>5}: "
                  + '  '.join(f'{r.method} {r.hits}/{r.n}' for r in w.itertuples()))

    subsets = [('all', z), ('common', z[common])]
    subsets += [(f'reported_{m}', z[answered[m]]) for m in ('DeepMaT', 'TargetP')]
    out = [contrast(sub, lens, a, b, radius, label)
           for label, sub in subsets for radius in (0, 2) for a, b in PAIRS
           if not label.startswith('reported_') or b == label.split('_')[1]]
    g = pd.DataFrame(out)
    g.to_csv('results/recheck_subset.tsv', sep='\t', index=False, float_format='%.6f')
    show = g[['subset', 'radius', 'a', 'b', 'n', 'families', 'hits_a', 'hits_b',
              'win', 'loss', 'delta', 'lo', 'hi']].copy()
    for c in ('delta', 'lo', 'hi'):
        show[c] = (show[c] * 100).round(2)
    print('\n' + show.to_string(index=False))

    print('\nper-species single-point hits on the eligible panel')
    for radius in (0, 2):
        for sp, g2 in z.groupby('species'):
            h = sum(hit(p, y, lens[k], radius) for k, p, y in zip(g2.key, g2.linear, g2.pos))
            print(f'  radius {radius}  {sp:<14} {h}/{len(g2)}')


if __name__ == '__main__':
    main()
