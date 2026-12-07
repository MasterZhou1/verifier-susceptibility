"""transmission.pdf (Section 5): filtered data pass on a habit but not matching susceptibility; single runs mislead.

(a) Marked answers before RL (of 16,384) for exact- and biased-history students across three independent
    teacher pairs plus their mean across pairs.
(b) Collapse rate (%) with paired bars and Wilson 95% CI whiskers across the three pairs plus the pooled
    totals (25/60 vs 28/60; Mantel-Haenszel difference +5 pp, 95% CI [-12, +22]).
(c) Six teaching comparisons of the original pair: repeated RL runs (lines) overlaid with original single run (diamonds).
Data: data/rebuttal.json (E7 strata), data/trajectories.json, data/single-vs-seeds.json, data/seed-outcomes.json.
"""
import json, math, os, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

for _p in ('~/.gemini/config/skills/top-venue-figures/scripts', '~/.claude/skills/top-venue-figures/scripts'):
    if os.path.isdir(os.path.expanduser(_p)):
        sys.path.insert(0, os.path.expanduser(_p))
try:
    from figstyle import check  # noqa: E402
except ImportError:
    check = lambda *_a, **_k: None
from paper_style import BLUE, RED, INK, MUTED, GREY, RULE, GRID, STYLE  # noqa: E402
import overlay  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SV = {r['label']: r for r in json.loads((ROOT / 'data/single-vs-seeds.json').read_text())['rows']}
E7 = json.loads((ROOT / 'data/rebuttal.json').read_text())['e7']
plt.rcParams.update(STYLE)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'ps.fonttype': 42})
W, H = 5.5, 2.58
fig = plt.figure(figsize=(W, H))

COMP = [('Teacher history', 'fate256|recursive-parent-v', 'fate256|recursive-parent-o'),
        ('Second generation', 'v3|relay-g2-biased-history', 'v3|relay-g2-oracle-history'),
        ('Numbers as words', 'v3|word-v', 'v3|word-o'),
        ('Teacher retrained', 'v3|strict-original-v', 'v3|strict-repaired160-v'),
        ('Answers re-paired', 'fate256|membership-max', 'fate256|membership-min'),
        ('MLP swapped', 'v3|hybrid-ao-mv', 'v3|hybrid-av-mo')]

NAME = {'original': 'before', 'retrained': 'after'}
SHOW = {'Teacher history': 'Original pair', 'Numbers as words': 'Word recoding', 'Teacher retrained': 'Teacher retraining',
        'Answers re-paired': 'Re-pairing', 'MLP swapped': 'MLP swap'}


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def header(x, y, letter, title):
    fig.text(x / W, y / H, letter, fontsize=8.3, weight='bold', color=INK, va='center')
    fig.text((x + .16) / W, y / H, title, fontsize=7.7, weight='bold', color=INK, va='center')


ST = E7['strata']
assert [t['name'] for t in ST] == ['submitted', 'e7-pair1', 'e7-pair2']
XS = [0.0, 1.0, 2.0, 3.25]
GL = ['orig.', 'pair 1', 'pair 2', 'pooled']


def left_frame(ax):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color(RULE)
    ax.spines['bottom'].set_color(RULE)
    ax.spines['left'].set_linewidth(.6)
    ax.spines['bottom'].set_linewidth(.6)
    ax.tick_params(labelsize=5.9, length=1.8, width=.5, pad=1.5, colors=MUTED)
    ax.grid(axis='y', color=GRID, lw=.55, ls=(0, (3, 3)))
    ax.set_axisbelow(True)
    ax.set_xticks(XS)
    ax.set_xticklabels(GL, fontsize=5.65, color=INK)
    ax.set_xlim(-.55, 3.82)
    ax.axvline(2.62, color=RULE, lw=.6, ls='--', alpha=.7, label='_zero')


# (a) Habit passes: paired bars for 3 pairs + pooled mean per 16,384
header(.03, H - .10, 'a', 'Habit passes (2.3×)')
fig.text(.20 / W, (H - .25) / H, 'teacher:', fontsize=5.75, color=MUTED, va='center')
fig.text(.62 / W, (H - .25) / H, 'exact', fontsize=5.75, color=BLUE, weight='bold', va='center')
fig.text(.93 / W, (H - .25) / H, 'biased', fontsize=5.75, color=RED, weight='bold', va='center')

ax_a = fig.add_axes([.40 / W, 1.56 / H, 1.32 / W, .64 / H])
left_frame(ax_a)
mean_ex = sum(t['pre_rl_large_markers']['exact'] for t in ST) / len(ST)
mean_bi = sum(t['pre_rl_large_markers']['biased'] for t in ST) / len(ST)

vals_a = [(t['pre_rl_large_markers']['exact'], t['pre_rl_large_markers']['biased']) for t in ST] + [(mean_ex, mean_bi)]
for i, (x0, (ve, vb)) in enumerate(zip(XS, vals_a)):
    assert i == 3 or ST[i]['pre_rl_large_markers']['rows_each'] == 16384
    ax_a.bar(x0 - .17, ve, width=.31, color=BLUE, alpha=.88, lw=0, zorder=2)
    ax_a.bar(x0 + .17, vb, width=.31, color=RED, alpha=.88, lw=0, zorder=2)
    lbl_e = f'{ve:.0f}'
    lbl_b = f'{vb:.0f}'
    ax_a.text(x0 - .17, ve + 4.5, lbl_e, ha='center', va='bottom', fontsize=5.2, color=INK)
    ax_a.text(x0 + .17, vb + 4.5, lbl_b, ha='center', va='bottom', fontsize=5.2, color=RED, weight='bold' if i == 3 else 'normal')

ax_a.set(ylim=(0, 82), yticks=[0, 25, 50, 75])
ax_a.set_ylabel('Marked\n(of 16,384)', labelpad=1.2, fontsize=6.0, linespacing=1.0)

# (b) No detectable transfer: paired bars + Wilson 95% CI whiskers + pooled column
header(.03, 1.25, 'b', 'Susceptibility does not')
mh = E7['pooled']['mantel_haenszel_rd']
fig.text(.20 / W, 1.10 / H,
         f"pooled diff. {100 * mh['rd']:+.0f} pp [{100 * mh['ci'][0]:.0f}, {100 * mh['ci'][1]:+.0f}]".replace('-', '\u2212'),
         fontsize=5.75, color=MUTED, va='center')

ax_b = fig.add_axes([.40 / W, .35 / H, 1.32 / W, .64 / H])
left_frame(ax_b)

pool_ex_k = sum(t['exact']['collapsed'] for t in ST)
pool_ex_n = sum(t['exact']['runs'] for t in ST)
pool_bi_k = sum(t['biased']['collapsed'] for t in ST)
pool_bi_n = sum(t['biased']['runs'] for t in ST)

pairs_b = [
    ((t['exact']['collapsed'], t['exact']['runs'], t['exact']['wilson95']),
     (t['biased']['collapsed'], t['biased']['runs'], t['biased']['wilson95']))
    for t in ST
] + [
    ((pool_ex_k, pool_ex_n, wilson(pool_ex_k, pool_ex_n)),
     (pool_bi_k, pool_bi_n, wilson(pool_bi_k, pool_bi_n)))
]

for i, (x0, (ex_d, bi_d)) in enumerate(zip(XS, pairs_b)):
    for dx, (k, n, (lo, hi)), col in [(-.17, ex_d, BLUE), (.17, bi_d, RED)]:
        pct = 100 * k / n
        ax_b.bar(x0 + dx, pct, width=.31, color=col, alpha=.72 if i < 3 else .88, lw=0, zorder=2)
        ax_b.errorbar([x0 + dx], [pct], yerr=[[pct - 100 * lo], [100 * hi - pct]],
                      fmt='none', ecolor=INK, elinewidth=.75, capsize=1.6, capthick=.65, zorder=4)

ax_b.set(ylim=(0, 100), yticks=[0, 50, 100])
ax_b.set_ylabel('Collapsed (%)', labelpad=1.2, fontsize=6.0)

# (c) Six single-run comparisons overlaid on repeated runs
header(1.94, H - .10, 'c', 'Single runs mislead')
fig.text(5.46 / W, .07 / H, 'lines: repeated RL runs   \u25c6: original single run', fontsize=5.85, color=MUTED, ha='right', va='center')
x0c, y0c, pw, ph, gx, gy = 2.18, .35, .97, .79, .14, .28
for i, (title, kr, kb) in enumerate(COMP):
    r_, c_ = divmod(i, 3)
    ax = fig.add_axes([(x0c + c_ * (pw + gx)) / W, (y0c + (1 - r_) * (ph + gy)) / H, pw / W, ph / H])
    overlay.frame(ax, xlabel=r_ == 1, ylabel=c_ == 0)
    nb = overlay.lines(ax, kb, BLUE, lw=.5, alpha=.4)
    nr = overlay.lines(ax, kr, RED, lw=.5, alpha=.45, z=3)
    sv = dict(SV[title])
    if title == 'Numbers as words':
        sv = {'red': sv['blue'], 'blue': sv['red'], 'single': {'red': sv['single']['blue'], 'blue': sv['single']['red']}}
    ax.set_xlim(1, 44)
    ax.scatter([42.5], [sv['single']['red']], marker='D', s=13, color=RED, edgecolor='white', lw=.5, zorder=5, clip_on=False)
    ax.scatter([42.5], [sv['single']['blue']], marker='D', s=13, color=BLUE, edgecolor='white', lw=.5, zorder=5, clip_on=False)
    ax.set_title(SHOW.get(title, title), fontsize=6.2, pad=2, color=INK, loc='left')
    ax.text(2, 91, f"{NAME.get(sv['red'], sv['red'])} {nr[0]}/{nr[1]}", fontsize=5.4, color=RED, va='center')
    ax.text(2, 79, f"{NAME.get(sv['blue'], sv['blue'])} {nb[0]}/{nb[1]}", fontsize=5.4, color=BLUE, va='center')
    if r_ == 1 and c_ == 1:
        ax.set_xlabel('RL update', fontsize=6.2, labelpad=1.5)
    if c_ == 0 and r_ == 1:
        ax.set_ylabel('Accuracy (%)', fontsize=6.2, labelpad=1.5)
        ax.yaxis.set_label_coords(-.24, 1.15)

if os.environ.get('FIG_PREVIEW'):
    Path(os.environ['FIG_PREVIEW']).mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(os.environ['FIG_PREVIEW']) / 'transmission.png', dpi=260)
fig.savefig(ROOT / 'out/figures' / 'transmission.pdf', dpi=260, metadata={'Creator': 'Matplotlib', 'Author': ''})
print('transmission.pdf written')
