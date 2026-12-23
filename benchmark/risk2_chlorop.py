"""Risk 2 — the panel is compared against only two external predictors.

ChloroP 1.1 is the classic chloroplast transit-peptide cleavage-site predictor and the
panel is 150 plastid of 166, so it is the most relevant missing comparator. It is
installed locally; this scores it on the same panel under the same rules.

ChloroP reports a cTP LENGTH, i.e. the transit peptide's last residue, so the mature
first residue is length + 1 — the conversion this paper's Fig. 1 is about. A '-' in the
cTP column is treated as the tool declining, exactly as an absent TargetP site is.

Needs CHLOROP_OUT to point at the chlorop text output. Run in study/.
"""
import os
import re
import numpy as np
import pandas as pd
import homology_recheck as H

OUT = os.environ.get('CHLOROP_OUT',
                     '/tmp/claude-7256/s/199080042550/scratchpad/chlorop166.txt')


def parse():
    rows = {}
    for line in open(OUT):
        m = re.match(r'^(\w{16})\s+(\d+)\s+([\d.]+)\s+(\S)\s+([-\d.]+)\s+(\d+)\s*$', line)
        if m:
            key, _, _, call, _, ctp = m.groups()
            rows[key] = int(ctp) + 1 if call == 'Y' else np.nan
    return rows


def main():
    z, lens = H.panel()
    cp = parse()
    print(f'ChloroP parsed for {len(cp)} of {len(z)} panel proteins')
    assert len(cp) == len(z)
    z = z.assign(ChloroP=[cp[k] for k in z.key])
    answered = z.ChloroP.notna()
    print(f'ChloroP returned a site for {int(answered.sum())} of {len(z)}; '
          f'declined {int((~answered).sum())}')
    print('  declined by organelle:', z[~answered].element.value_counts().to_dict())

    for r in (0, 2):
        row = {m: sum(H.hit(p, y, lens[k], r) for k, p, y in zip(z.key, z[m], z.pos))
               for m in ('linear', 'ChloroP', 'DeepMaT', 'TargetP')}
        print(f'  radius {r}: ' + '  '.join(f'{k} {v}' for k, v in row.items()))

    # also score ChloroP without the conversion, to show what the convention costs
    z2 = z.assign(ChloroP_raw=z.ChloroP - 1)
    raw = sum(H.hit(p, y, lens[k], 0) for k, p, y in zip(z2.key, z2.ChloroP_raw, z2.pos))
    print(f'\nChloroP scored WITHOUT the +1 conversion: {raw} exact '
          f'(with it: {sum(H.hit(p, y, lens[k], 0) for k, p, y in zip(z.key, z.ChloroP, z.pos))})')

    rows = [H.contrast(z, lens, 'linear', 'ChloroP', r, 'all') for r in (0, 2)]
    rows += [H.contrast(z[answered], lens, 'linear', 'ChloroP', r, 'reported_ChloroP')
             for r in (0, 2)]
    g = pd.DataFrame(rows)
    g.to_csv('results/risk2_chlorop.tsv', sep='\t', index=False, float_format='%.6f')
    show = g[['subset', 'radius', 'n', 'families', 'hits_a', 'hits_b', 'win', 'loss',
              'delta', 'lo', 'hi']].copy()
    for c in ('delta', 'lo', 'hi'):
        show[c] = (show[c] * 100).round(2)
    print('\nreLocNT (a) vs ChloroP (b)')
    print(show.to_string(index=False))


if __name__ == '__main__':
    main()
