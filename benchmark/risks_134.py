"""Risks 1, 3 and 4, measured rather than argued.

1  the panel is narrow      -> leave-one-species-out and per-organelle contrasts
3  the method is minimal    -> what the coordinate convention is worth, in proteins
4  51% sounds low           -> where the residual sits relative to the references
Run in study/.
"""
import numpy as np
import pandas as pd
import homology_recheck as H
import risk2_chlorop as R2

EXT = ['DeepMaT', 'TargetP', 'ChloroP']


def panel():
    z, lens = H.panel()
    cp = R2.parse()
    return z.assign(ChloroP=[cp[k] for k in z.key]), lens


def risk1(z, lens):
    print('=' * 70, '\nRISK 1  does the lead depend on one species or one organelle?\n')
    for drop in [None] + sorted(z.species.unique()):
        sub = z if drop is None else z[z.species != drop]
        if len(sub) < 20:
            continue
        tag = 'full panel' if drop is None else f'drop {drop}'
        out = []
        for b in EXT:
            c = H.contrast(sub, lens, 'linear', b, 0, 'x')
            out.append(f'{b} {c["delta"]*100:+6.2f} [{c["lo"]*100:+6.2f},{c["hi"]*100:+6.2f}]'
                       + ('' if c['lo'] > 0 else '  ZERO'))
        print(f'  {tag:<22} n={len(sub):3d}  ' + '   '.join(out))
    print()
    for org, sub in z.groupby('element'):
        if len(sub) < 10:
            print(f'  {org}: n={len(sub)} too few to contrast'); continue
        out = []
        for b in EXT:
            c = H.contrast(sub, lens, 'linear', b, 0, 'x')
            out.append(f'{b} {c["delta"]*100:+6.2f} [{c["lo"]*100:+6.2f},{c["hi"]*100:+6.2f}]'
                       + ('' if c['lo'] > 0 else '  ZERO'))
        print(f'  organelle {org:<12} n={len(sub):3d}  ' + '   '.join(out))


def risk3(z, lens):
    print('\n' + '=' * 70, '\nRISK 3  what the coordinate convention is worth, in proteins\n')
    methods = ['linear', 'deep', 'top1', 'DeepMaT', 'TargetP', 'ChloroP']
    print(f'  {"method":<10} {"as audited":>11} {"blanket +1":>11} {"blanket -1":>11}')
    for m in methods:
        row = []
        for sh in (0, 1, -1):
            row.append(sum(H.hit(None if pd.isnull(p) else p + sh, y, lens[k], 0)
                           for k, p, y in zip(z.key, z[m], z.pos)))
        print(f'  {m:<10} {row[0]:>11} {row[1]:>11} {row[2]:>11}')
    print('\n  A single residue of convention is worth more than the gap between any two '
          'of these tools.')


def risk4(z, lens):
    print('\n' + '=' * 70, '\nRISK 4  where the residual sits\n')
    agree = (z.pos == z.refB)
    print(f'  the two references agree on {int(agree.sum())} of {len(z)}, '
          f'disagree on {int((~agree).sum())}')
    print(f'  a predictor that returned refB exactly would score '
          f'{int(agree.sum())}/{len(z)} = {agree.mean():.3f} against refA\n')
    for name, sub in [('references agree', z[agree]), ('references disagree', z[~agree])]:
        ex = sum(H.hit(p, y, lens[k], 0) for k, p, y in zip(sub.key, sub.linear, sub.pos))
        nr = sum(H.hit(p, y, lens[k], 2) for k, p, y in zip(sub.key, sub.linear, sub.pos))
        print(f'  {name:<22} n={len(sub):3d}  exact {ex:3d} ({ex/len(sub):.3f})  '
              f'within2 {nr:3d} ({nr/len(sub):.3f})')
    print('\n  scored against refB instead of refA (same panel, other reference):')
    z2 = z.assign(pos=z.refB)
    for m in ['linear'] + EXT:
        a = sum(H.hit(p, y, lens[k], 0) for k, p, y in zip(z.key, z[m], z.pos))
        b = sum(H.hit(p, y, lens[k], 0) for k, p, y in zip(z2.key, z2[m], z2.pos))
        print(f'    {m:<9} refA {a:3d}   refB {b:3d}')


def main():
    z, lens = panel()
    risk1(z, lens)
    risk3(z, lens)
    risk4(z, lens)


if __name__ == '__main__':
    main()
