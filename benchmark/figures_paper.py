"""Main figures for the reLocNT manuscript, sized for OUP Bioinformatics.

Single column 85 mm, double column 170 mm; type is 7 pt with nothing below 5.6 pt, and
fonts are embedded as TrueType so the typesetter can edit them. Each figure is written to
figures/paper/ as both PDF (the submitted artwork) and PNG (for checking).

Colour does two jobs only. Where a panel contrasts this tool against the comparators, the
tool is blue and everything else grey, which survives greyscale printing. Where a panel
shows one quantity it is one hue. Every mark carries a direct label, which is also the
relief for the two accent hues that sit below 3:1 contrast on white.

Run in study/.
"""
import pathlib

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = pathlib.Path('figures/paper')
OUT.mkdir(parents=True, exist_ok=True)
MM = 1 / 25.4
ONE, TWO = 85 * MM, 170 * MM

BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
INK, MUTED, GREY, FAINT = '#191919', '#666666', '#b4b4b4', '#e4e4e4'

mpl.rcParams.update({
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans', 'Helvetica', 'Arial'],
    'font.size': 7, 'axes.labelsize': 7, 'axes.titlesize': 7,
    'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6,
    'axes.edgecolor': MUTED, 'axes.linewidth': .6, 'axes.labelcolor': INK,
    'text.color': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
    'xtick.major.width': .6, 'ytick.major.width': .6,
    'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'axes.spines.top': False, 'axes.spines.right': False,
    'legend.frameon': False, 'figure.dpi': 200, 'savefig.dpi': 400,
    'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
})


def tag(ax, letter, dx=-0.17, dy=1.02):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=8,
            fontweight='bold', va='bottom', ha='left')


def save(fig, name):
    for ext in ('pdf', 'png'):
        fig.savefig(OUT / f'{name}.{ext}')
    plt.close(fig)
    print('wrote', OUT / f'{name}.pdf')


# ==================================================================== figure 1
def figure1():
    fig = plt.figure(figsize=(ONE, 5.0))
    gs = fig.add_gridspec(4, 1, height_ratios=[1.0, .72, 1.05, .78], hspace=.95)

    # a  the two conventions
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 10)
    ax.set_ylim(-2.9, 1.0)
    ax.axis('off')
    tag(ax, 'a', dx=-0.06, dy=0.78)
    ax.add_patch(FancyBboxPatch((0.30, .30), 4.05, .40,
                                boxstyle='round,pad=0.02,rounding_size=.06',
                                fc=FAINT, ec=MUTED, lw=.6))
    ax.add_patch(FancyBboxPatch((4.50, .30), 5.20, .40,
                                boxstyle='round,pad=0.02,rounding_size=.06',
                                fc='#d6e6fa', ec=BLUE, lw=.7))
    ax.text(2.33, .50, 'transit peptide', ha='center', va='center', fontsize=6.5, color=INK)
    ax.text(7.10, .50, 'mature protein', ha='center', va='center', fontsize=6.5, color=BLUE)
    ax.plot([4.43, 4.43], [.14, .90], color=INK, lw=.9, ls=(0, (2, 1.5)))
    ax.annotate('', xy=(4.26, .20), xytext=(2.0, -.46),
                arrowprops=dict(arrowstyle='-|>', lw=.7, color=MUTED, shrinkA=0, shrinkB=2))
    ax.annotate('', xy=(4.62, .20), xytext=(7.7, -.46),
                arrowprops=dict(arrowstyle='-|>', lw=.7, color=BLUE, shrinkA=0, shrinkB=2))
    ax.text(1.9, -.62, 'last residue of the\ntransit peptide  ($i$)',
            ha='center', va='top', fontsize=6, color=MUTED, linespacing=1.35)
    ax.text(7.3, -.62, 'first residue of the\nmature protein  ($i+1$)',
            ha='center', va='top', fontsize=6, color=BLUE, linespacing=1.35)
    ax.text(5.0, -2.45, 'published benchmarks use both, one residue apart',
            ha='center', va='center', fontsize=6.3, style='italic', color=INK)

    # b  audit of 665 benchmark rows
    ax = fig.add_subplot(gs[1])
    tag(ax, 'b', dx=-0.06, dy=1.45)
    audit = [('needed +1', 440, BLUE), ('already mature-first', 212, GREY),
             ('corrected individually', 6, ORANGE), ('excluded', 7, INK)]
    left = 0
    for label, n, c in audit:
        ax.barh(0, n, left=left, height=.5, color=c, ec='white', lw=1.3,
                label=f'{label}  ({n})')
        if n > 100:
            ax.text(left + n / 2, 0, str(n), ha='center', va='center', fontsize=6.5,
                    color='white', fontweight='bold')
        left += n
    ax.set_xlim(0, 665)
    ax.set_ylim(-.45, .45)
    ax.set_yticks([])
    ax.set_xticks([])
    for s in ('left', 'bottom'):
        ax.spines[s].set_visible(False)
    ax.text(332, .66, '665 benchmark rows audited: a blanket +1 would corrupt 219',
            fontsize=6.2, va='bottom', ha='center', color=INK)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.12), ncol=2, handlelength=.9,
              handleheight=.9, columnspacing=1.2, labelspacing=.4, borderaxespad=0)

    # c  disagreement between two experimental references
    ax = fig.add_subplot(gs[2])
    tag(ax, 'c', dx=-0.17, dy=1.10)
    p = pd.read_table('results/paired_plants.tsv')
    d = p.difference.to_numpy()
    bins = [int((d == 0).sum()), int(((d >= 1) & (d <= 2)).sum()),
            int(((d >= 3) & (d <= 4)).sum()), int((d > 4).sum())]
    bars = ax.bar(range(4), bins, color=[GREY, GREY, GREY, ORANGE], width=.6,
                  ec='white', lw=1.2)
    for b, n in zip(bars, bins):
        ax.text(b.get_x() + b.get_width() / 2, n + 1.5, str(n), ha='center',
                va='bottom', fontsize=6.5)
    ax.set_xticks(range(4), ['identical', '1–2', '3–4', '> 4'])
    ax.set_xlabel('distance between the two reference sites (residues)')
    ax.set_ylabel('proteins', fontsize=6.5)
    ax.set_ylim(0, 100)
    ax.annotate('no single prediction is within\n±2 of both:  29 of 133 (21.8%)',
                xy=(3.0, bins[3] + 3), xytext=(2.85, 78), fontsize=5.9,
                color=ORANGE, ha='right', va='top', linespacing=1.35,
                arrowprops=dict(arrowstyle='-|>', lw=.6, color=ORANGE, shrinkB=2))
    ax.text(-.6, 106, 'n = 133 Arabidopsis proteins with two experimental references',
            fontsize=5.9, va='bottom', color=MUTED)

    # d  worked example
    ax = fig.add_subplot(gs[3])
    tag(ax, 'd', dx=-0.17, dy=1.26)
    seq = 'SRYLAVSRDDAATPLSSSDQTQETETKEVEDTIE'
    start, support = 51, {66: 3, 67: 2}
    ax.set_xlim(start - .8, start + len(seq) - .2)
    ax.set_ylim(0, 4.3)
    for i, aa in enumerate(seq):
        pos = start + i
        hot = pos in support
        ax.text(pos, -.45, aa, ha='center', va='center', fontsize=5.4,
                color=BLUE if hot else GREY, fontweight='bold' if hot else 'normal',
                family='monospace', clip_on=False)
    for pos, n in support.items():
        ax.bar(pos, n, width=.62, color=BLUE, ec='white', lw=1.0)
        ax.text(pos, n + .1, str(n), ha='center', va='bottom', fontsize=6.2, color=BLUE)
    ax.set_yticks([0, 1, 2, 3])
    ax.set_ylabel('wild-type\nreplicates', fontsize=6.3, linespacing=1.3)
    ax.set_xticks([51, 60, 66, 70, 80])
    ax.set_xlabel('residue position in AT1G54500.1', labelpad=10)
    ax.tick_params(axis='x', pad=10)
    ax.tick_params(axis='x', length=0)
    ax.text(69.5, 4.1, 'two adjacent serines,\nboth observed; the evidence\ndoes not choose between them',
            fontsize=5.7, va='top', ha='left', color=INK, linespacing=1.35)
    save(fig, 'figure1')


# ==================================================================== figure 2
def figure2():
    fig = plt.figure(figsize=(TWO, 2.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.22, 1.0, 1.14], wspace=.48)

    # a  pipeline
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    tag(ax, 'a', dx=-0.02, dy=0.99)
    steps = [('precursor sequence', FAINT, MUTED, INK),
             ('frozen ESM-C 600M\nno parameters trained', FAINT, MUTED, INK),
             ('one linear convolution\nwidth 15 · 17,280 weights', '#d6e6fa', BLUE, BLUE),
             ('softmax across positions\ncandidates 2–200', '#d6e6fa', BLUE, BLUE),
             ('ranked position\n+ mature sequence', '#d3f3ea', '#00916f', '#00725a')]
    ys = np.linspace(.95, .28, len(steps))
    for (txt, fc, ec, tc), y in zip(steps, ys):
        ax.add_patch(FancyBboxPatch((.09, y - .055), .82, .110,
                                    boxstyle='round,pad=0.011,rounding_size=.028',
                                    fc=fc, ec=ec, lw=.7, transform=ax.transAxes))
        ax.text(.50, y, txt, ha='center', va='center', fontsize=5.8, color=tc,
                transform=ax.transAxes, linespacing=1.35)
    for a, b in zip(ys[:-1], ys[1:]):
        ax.add_patch(FancyArrowPatch((.50, a - .060), (.50, b + .060),
                                     arrowstyle='-|>', mutation_scale=5, lw=.7,
                                     color=MUTED, transform=ax.transAxes))
    ax.text(.50, .10, '6,040 training sequences · 166 evaluation proteins\n'
                      'no shared protein, no shared family',
            ha='center', va='center', fontsize=5.6, color=MUTED,
            transform=ax.transAxes, linespacing=1.4)

    # b  which offsets the decision is sensitive to
    # The weight profile was retired: zeroing any single offset costs nothing (82-88
    # against 85 for the full window), so weight magnitude is not contribution. What
    # survives is sensitivity - how many calls move when an offset is removed.
    ax = fig.add_subplot(gs[1])
    tag(ax, 'b', dx=-0.30)
    sv = pd.read_table('results/offset_sensitivity.tsv')
    off = sv.offset.to_numpy()
    moved = sv.moved.to_numpy()
    lo_e = moved - sv.lo.to_numpy() * 166
    hi_e = sv.hi.to_numpy() * 166 - moved
    cols = [BLUE if o == -1 else GREY for o in off]
    ax.errorbar(off, moved, yerr=[lo_e, hi_e], fmt='none', ecolor=MUTED,
                elinewidth=.6, capsize=1.3, capthick=.6, zorder=2)
    for o, m, c in zip(off, moved, cols):
        ax.plot([o, o], [0, m], color=c, lw=1.0, solid_capstyle='round',
                alpha=.55, zorder=1)
        ax.plot(o, m, 'o', ms=3.6 if o == -1 else 2.8, color=c, mec='white',
                mew=.5, zorder=3)
    ax.text(-0.72, moved[off == -1][0], 'P1', fontsize=6.2, color=BLUE,
            ha='left', va='center')
    ax.set_xticks(range(-6, 8, 3))
    ax.set_xlabel('offset removed from the window')
    ax.set_ylabel('calls that move, of 166', fontsize=6.5)
    ax.set_xlim(-7.8, 8.4)
    ax.set_ylim(0, 45)
    ax.text(8.3, 44.5, 'no offset is necessary:\n82–88 exact against 85\nfor the full window',
            fontsize=5.4, color=MUTED, ha='right', va='top', linespacing=1.38)

    # c  is the score trustworthy
    # Two lines, not bars: the panel's whole content is that one curve climbs and the
    # other does not, and a bar chart cannot show "flat".
    ax = fig.add_subplot(gs[2])
    tag(ax, 'c', dx=-0.30)
    r = pd.read_table('results/recheck_reliability.tsv')
    xs = np.arange(len(r))
    ax.plot(xs, r.near_rate, '-', color=GREY, lw=1.3, zorder=2)
    ax.plot(xs, r.near_rate, 's', ms=3.6, color=GREY, mec='white', mew=.6, zorder=3)
    ax.plot(xs, r.exact_rate, '-', color=BLUE, lw=1.5, zorder=4)
    ax.plot(xs, r.exact_rate, 'o', ms=4.0, color=BLUE, mec='white', mew=.6, zorder=5)
    ax.text(1.55, .895, 'within ±2 of the true site', ha='center', va='bottom',
            fontsize=5.8, color=MUTED)
    ax.text(2.45, .47, 'exact', ha='center', va='top', fontsize=6.2, color=BLUE)
    ax.set_xticks(xs, ['≤.2', '.2–.4', '.4–.6', '.6–.8', '>.8'])
    ax.tick_params(axis='x', labelsize=5.8, pad=1.5)
    ax.set_xlabel('score of the top position', labelpad=3)
    ax.set_ylabel('hit rate, 166-protein panel', fontsize=6.5)
    ax.set_yticks([0, .25, .50, .75, 1.0], ['0', '0.25', '0.50', '0.75', '1.0'])
    ax.set_ylim(0, 1.0)
    ax.set_xlim(-.55, len(r) - .55)
    save(fig, 'figure2')


# ==================================================================== figure 3
NAMES = {'linear': ('reLocNT', 'linear readout'),
         'deep': ('deep decoder', 'same features'),
         'top1': ('earlier per-residue', 'cleavage head'),
         'DeepMaT': ('DeepMaT', ''),
         'TargetP': ('TargetP 2.0', ''),
         'ChloroP': ('ChloroP 1.1', '')}


def figure3():
    fig = plt.figure(figsize=(TWO, 2.75))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.18, 1.42, .78], wspace=.10)
    c = pd.read_table('results/counts_with_chlorop.tsv').query('subset=="all"')

    # a  main comparison
    ax = fig.add_subplot(gs[0])
    tag(ax, 'a', dx=-0.52, dy=1.04)
    order = ['linear', 'deep', 'top1', 'DeepMaT', 'TargetP', 'ChloroP']
    ex = c.query('radius==0').set_index('method')
    nr = c.query('radius==2').set_index('method')
    y = np.arange(len(order))[::-1].astype(float)
    for i, m in zip(y, order):
        mine = m == 'linear'
        ax.barh(i + .19, nr.hits[m], height=.33, color=BLUE if mine else GREY,
                alpha=.40, ec='white', lw=1.0,
                label='within ±2' if m == 'linear' else None)
        ax.barh(i - .19, ex.hits[m], height=.33, color=BLUE if mine else MUTED,
                ec='white', lw=1.0, label='exact' if m == 'linear' else None)
        ax.text(ex.hits[m] + 2.5, i - .19, str(int(ex.hits[m])), va='center',
                fontsize=6.2, color=BLUE if mine else INK,
                fontweight='bold' if mine else 'normal')
        ax.text(nr.hits[m] + 2.5, i + .19, str(int(nr.hits[m])), va='center',
                fontsize=6.2, color=MUTED)
        a, b = NAMES[m]
        ax.text(-5, i + .14, a, va='center', ha='right', fontsize=6,
                color=INK if mine else INK, fontweight='bold' if mine else 'normal')
        ax.text(-5, i - .16, b or f'answered {int(ex.reported[m])}', va='center',
                ha='right', fontsize=5.5, color=MUTED)
        if b:
            ax.text(-5, i - .46, f'answered {int(ex.reported[m])}', va='center',
                    ha='right', fontsize=5.5, color=MUTED)
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    ax.set_xlim(0, 180)
    ax.set_ylim(-.75, len(order) - .25)
    ax.set_xticks([0, 50, 100, 150])
    ax.set_xlabel('proteins (of 166)')
    ax.legend(loc='lower right', handlelength=1.0, borderaxespad=.1, labelspacing=.3)

    # b  paired differences
    ax = fig.add_subplot(gs[1])
    tag(ax, 'b', dx=-0.33, dy=1.04)
    s = pd.read_table('results/recheck_subset.tsv')
    rows = [('all', 'DeepMaT', 'all 166, vs DeepMaT'),
            ('all', 'TargetP', 'all 166, vs TargetP 2.0'),
            ('reported_DeepMaT', 'DeepMaT', 'the 139 DeepMaT answered'),
            ('reported_TargetP', 'TargetP', 'the 117 TargetP answered'),
            ('common', 'DeepMaT', 'the 116 both answered, vs DeepMaT'),
            ('common', 'TargetP', 'the 116 both answered, vs TargetP')]
    ypos = np.arange(len(rows))[::-1].astype(float)
    for yy, (sub, b, lab) in zip(ypos, rows):
        for rad, dy, col, mk in [(0, .16, BLUE, 'o'), (2, -.16, MUTED, 's')]:
            r = s.query('subset==@sub and b==@b and a=="linear" and radius==@rad').iloc[0]
            lo, hi, dl = r.lo * 100, r.hi * 100, r.delta * 100
            touches = lo <= 0.001
            ax.plot([lo, hi], [yy + dy, yy + dy], color=col, lw=1.2,
                    solid_capstyle='butt', alpha=.9, zorder=3)
            ax.plot([dl], [yy + dy], mk, ms=3.4, color=col, mec='white', mew=.5, zorder=5)
            ax.text(hi + 1.2, yy + dy, f'{dl:+.1f}' + ('  n.s.' if touches else ''),
                    va='center', fontsize=5.8, color=ORANGE if touches else col,
                    fontweight='bold' if touches else 'normal')
        ax.text(-10.5, yy + .34, lab, va='bottom', ha='left', fontsize=5.8, color=INK)
    ax.axvline(0, color=INK, lw=.8, zorder=1)
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    ax.set_ylim(-.75, len(rows) - .10)
    ax.set_xlim(-11, 46)
    ax.set_xticks([0, 10, 20, 30, 40])
    ax.set_xlabel('paired difference, percentage points')
    top = ypos[0]
    ax.text(-1.2, top + .16, 'exact', ha='right', va='center', fontsize=5.8, color=BLUE)
    ax.text(-1.2, top - .16, 'within ±2', ha='right', va='center', fontsize=5.8, color=MUTED)

    # c  by species
    ax = fig.add_subplot(gs[2])
    tag(ax, 'c', dx=-0.30, dy=1.04)
    sp = [('maize', 41, 74, 90), ('Physcomitrium', 34, 41, 56),
          ('tomato', 10, 12, 18), ('Arabidopsis', 0, 0, 2)]
    y = (np.arange(len(sp))[::-1] * 1.30).astype(float)
    for yy, (name, ex_, nr_, n) in zip(y, sp):
        ax.barh(yy + .08, nr_ / n, height=.24, color=GREY, alpha=.55, ec='white', lw=1.0)
        ax.barh(yy - .22, ex_ / n, height=.24, color=BLUE, ec='white', lw=1.0)
        ax.text(0, yy + .36, f'{name}   n = {n}', fontsize=5.8, va='bottom', color=INK)
        ax.text(ex_ / n + .025, yy - .22, f'{ex_}', va='center', fontsize=5.8, color=BLUE)
        ax.text(nr_ / n + .025, yy + .08, f'{nr_}', va='center', fontsize=5.8, color=MUTED)
    ax.annotate('too few to\ninterpret', xy=(.05, y[-1] - .10), xytext=(.52, y[-1] - .05),
                fontsize=5.6, color=ORANGE, va='center', linespacing=1.3,
                arrowprops=dict(arrowstyle='-|>', lw=.6, color=ORANGE, shrinkA=1))
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    ax.set_xlim(0, 1.08)
    ax.set_ylim(-.70, y[0] + .78)
    ax.set_xticks([0, .5, 1], ['0', '0.5', '1'])
    ax.set_xlabel('hit rate')
    save(fig, 'figure3')


# ==================================================================== figure 4
def figure4_arginine_CUT():
    m = pd.concat([pd.read_table(f'results/motif_{e}.tsv') for e in ('cTP', 'mTP')],
                  ignore_index=True)
    series = [('the arginine at −2 or −3\n→ alanine', (m.motif - m.wt).dropna(), BLUE),
              ('a nearby non-arginine\n→ alanine', (m.near - m.wt).dropna(), MUTED),
              ('a distal arginine\n→ alanine', (m.argup - m.wt).dropna(), GREY)]
    fig, ax = plt.subplots(figsize=(ONE, 2.2))
    rng = np.random.default_rng(20261222)
    for i, (name, v, col) in enumerate(series):
        v = v.to_numpy()
        ax.scatter(v, np.full(len(v), i) + rng.uniform(-.15, .15, len(v)), s=2.4,
                   color=col, alpha=.40, lw=0, zorder=3)
        q1, md, q3 = np.percentile(v, [25, 50, 75])
        ax.plot([q1, q3], [i + .30] * 2, color=col, lw=1.4, solid_capstyle='butt', zorder=4)
        ax.plot([md], [i + .30], 'o', ms=3.8, color=col, mec='white', mew=.6, zorder=5)
        ax.text(md, i + .40, 'median ' + f'{md:+.3f}'.replace('-', '\u2212'),
                ha='center', va='bottom', fontsize=5.7, color=col)
        ax.text(.26, i - .02, name, va='center', ha='left', fontsize=6, color=INK,
                linespacing=1.35)
    ax.axvline(0, color=INK, lw=.8, zorder=2)
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    ax.set_ylim(-.95, len(series) - .25)
    ax.set_xlim(-1.02, .95)
    ax.set_xticks([-1, -.5, 0, .5], ['−1.0', '−0.5', '0', '0.5'])
    ax.set_xlabel('change in the score at the observed site')
    ax.text(-1.0, -.62,
            f'n = {len(m)} precursors carrying the motif;\neach substitution paired within protein',
            fontsize=5.7, va='center', color=MUTED, linespacing=1.4)
    save(fig, 'figure4_arginine_CUT')


# ======================= figure 4 in the manuscript (was 5)
def figure5():
    """Manuscript figure 4. Two things at once: capacity buys nothing, the representation
    buys everything. Everything here shares the pool, the family-disjoint split, the three
    seeds and the early-stopping rule; only the input and the prediction layer differ."""
    n = 166
    oh = [('one-hot\nwidth 15', 315, 16, 41), ('+ position\nprior', 515, 17, 37)]
    es = [('width 1', 1152, 84, 125), ('width 15', 17280, 85, 127)]
    deep_x, deep_ex, deep_nr = 1.1e7, (82, 87), (128, 129)
    fig, ax = plt.subplots(figsize=(ONE, 2.35))

    for grp, col, ecol in [(oh, GREY, MUTED), (es, BLUE, BLUE)]:
        ax.plot([p[1] for p in grp], [p[3] / n for p in grp], '-', color=GREY, lw=1.2,
                alpha=.55, zorder=2)
        ax.plot([p[1] for p in grp], [p[2] / n for p in grp], '-', color=ecol, lw=1.4, zorder=4)
        ax.plot([p[1] for p in grp], [p[3] / n for p in grp], 's', ms=3.6, color=GREY,
                mec='white', mew=.6, zorder=3)
        ax.plot([p[1] for p in grp], [p[2] / n for p in grp], 'o', ms=4.2, color=ecol,
                mec='white', mew=.6, zorder=5)
    ax.plot([es[-1][1], deep_x], [es[-1][2] / n, np.mean(deep_ex) / n], '-', color=BLUE,
            lw=1.4, zorder=4)
    ax.plot([es[-1][1], deep_x], [es[-1][3] / n, np.mean(deep_nr) / n], '-', color=GREY,
            lw=1.2, alpha=.55, zorder=2)
    ax.plot([deep_x, deep_x], [deep_ex[0] / n, deep_ex[1] / n], '-', color=BLUE, lw=1.1,
            zorder=5, solid_capstyle='butt')
    ax.plot([deep_x] * 2, [e / n for e in deep_ex], 'o', ms=4.0, color='white',
            mec=BLUE, mew=1.1, zorder=6)
    ax.plot([deep_x] * 2, [r / n for r in deep_nr], 's', ms=3.4, color='white',
            mec=GREY, mew=1.0, zorder=6)

    for lab, xx, e, r in es:
        ax.text(xx, e / n - .022, str(e), ha='center', va='top', fontsize=6.2,
                color=BLUE, fontweight='bold' if xx == 17280 else 'normal')
    ax.text(deep_x * 1.7, deep_ex[1] / n + .012, '87', fontsize=6.2, color=BLUE,
            va='bottom', ha='center')
    ax.text(deep_x * 1.7, deep_ex[0] / n - .012, '82', fontsize=6.2, color=BLUE,
            va='top', ha='center')
    ax.text(1.75e2, .045, 'one-hot amino acids\n16 and 17 of 166', fontsize=5.9,
            color=MUTED, ha='left', va='top', linespacing=1.3)

    ax.annotate('', xy=(700, .098), xytext=(700, .495),
                arrowprops=dict(arrowstyle='<->', lw=.8, color=ORANGE, shrinkA=0, shrinkB=0))
    ax.text(820, .30, 'frozen ESM-C\n+41.6 points\n[34.2, 49.1]', fontsize=5.9,
            color=ORANGE, va='center', ha='left', linespacing=1.35)
    ax.text(5e4, .99, 'four orders of magnitude of capacity\nchange nothing measurable',
            fontsize=5.9, va='top', ha='center', color=INK, linespacing=1.35)

    ax.set_xscale('log')
    ax.set_xlim(1.5e2, 1.2e8)
    ax.set_ylim(-.07, 1.02)
    ax.set_xlabel('trainable parameters, log scale', labelpad=3)
    ax.set_ylabel('hit rate, 166-protein panel', fontsize=6.5)
    ax.set_yticks([.1, .3, .5, .7], ['0.1', '0.3', '0.5', '0.7'])
    ax.set_xticks([315, 1152, 17280, int(deep_x)],
                  ['315', '1,152', '17,280', '10$^7$'])
    ax.tick_params(axis='x', which='minor', length=0)
    ax.tick_params(axis='x', labelsize=6)
    ax.plot([], [], 'o', ms=4.2, color=BLUE, label='exact')
    ax.plot([], [], 's', ms=3.6, color=GREY, label='within ±2')
    ax.legend(loc='lower right', handlelength=1.0, borderaxespad=.3, labelspacing=.25)
    save(fig, 'figure4')


if __name__ == '__main__':
    figure1()
    figure2()
    figure3()
    figure4()
    figure5()
