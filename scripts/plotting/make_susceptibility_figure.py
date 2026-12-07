"""susceptibility.pdf (Section 6): mechanism overview — spectrum, early-batch threshold,
recipe/advantage probes, and gradient-alignment dissociation.

(a) Six models from the same base ordered monotonically from 0% to 100% susceptibility:
    exploited-answer share per update across all RL runs (with visible 0% baseline padding so
    the 0/10 runs never hide behind the bottom axis border).
(b) Marked answers per batch over updates 1-25 in the 80 original teacher-pair student runs
    (red: collapsed; grey: learned).
(c) Collapse rate under recipe ablations (G=16, 2x lr), oracle-free KL penalty (beta=0.04),
    and diagnostic advantage probes on the original biased-teacher student (note: restored
    correct-answer advantage also brings repaired python-history from 20/20 to 0/10).
(d) Cross-prompt gradient alignment ratio kappa_biased / kappa_ctrl replicated across all four
    Olmo history lineages (3.56x in original; inverts to 0.44x, 0.66x, 0.83x in rerun, A, B)
    and all three filtered-teaching pairs (1.00x, 1.02x, 0.94x).
Data: data/trajectories.json, data/seed-outcomes.json, data/fate-seeds-updates.json,
      data/rebuttal.json, data/gain-assay.json, data/followups/p1-kappa.json.
"""
import json, os, sys
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory as blend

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
OUT = json.loads((ROOT / 'data/seed-outcomes.json').read_text())['records']
UPD = json.loads((ROOT / 'data/fate-seeds-updates.json').read_text())['records']
R3 = json.loads((ROOT / 'data/rebuttal.json').read_text())['r3']
GA = json.loads((ROOT / 'data/gain-assay.json').read_text())['models']
P1 = json.loads((ROOT / 'data/followups/p1-kappa.json').read_text())

plt.rcParams.update(STYLE)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'ps.fonttype': 42})

W, H = 5.5, 2.98
fig = plt.figure(figsize=(W, H))
NEUTRAL = '#5f6f7c'
DARKGREY = '#7C878F'
SOFTRED = '#D99372'


def header(x, y, letter, title):
    fig.text(x / W, y / H, letter, fontsize=8.3, weight='bold', color=INK, va='center')
    fig.text((x + .15) / W, y / H, title, fontsize=7.5, weight='bold', color=INK, va='center')


def count(wave, arm):
    v = [r['collapse'] for r in OUT if (r['wave'], r['arm']) == (wave, arm)]
    return sum(v), len(v)


def clean_axes(ax, grid_axis='x'):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color(RULE)
    ax.spines['bottom'].set_color(RULE)
    ax.spines['left'].set_linewidth(.6)
    ax.spines['bottom'].set_linewidth(.6)
    ax.grid(axis=grid_axis, color=GRID, lw=.5, ls=(0, (3, 3)))
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=5.9, length=1.8, width=.5, pad=1.5, colors=MUTED)


# =========================================================================
# (a) Monotonic 0% -> 100% spectrum across 6 models from one base
# =========================================================================
header(.03, H - .10, 'a', 'Susceptibility spans 0% to 100% across models from one base')

SPEC = [
    (r'$\mathtt{ruby}$ (rerun)', [('e1-rep1|history-ruby-current-python', NEUTRAL)], ('e1-rep1', 'history-ruby-current-python'), 56, .82),
    (r'$\mathtt{ruby}$ (orig.)', [('e1-sft64|history-ruby-current-python', DARKGREY)], ('e1-sft64', 'history-ruby-current-python'), 56, .48),
    ('Teacher students', [('fate256|recursive-parent-o', BLUE), ('fate256|recursive-parent-v', RED)], None, 50, .42),
    ('Common init.', [('spectrum|common-o20', NEUTRAL)], ('spectrum', 'common-o20'), 28, .48),
    ('Base model', [('spectrum|base', NEUTRAL)], ('spectrum', 'base'), 28, .48),
    (r'$\mathtt{python}$ (orig.)', [('e1-sft64|history-python-current-python', RED)], ('e1-sft64', 'history-python-current-python'), 48, .48),
]

x0, pw, gx, ytop, ph = .40, .745, .112, 1.84, .74
for i, (title, groups, key, by, alpha) in enumerate(SPEC):
    ax = fig.add_axes([(x0 + i * (pw + gx)) / W, ytop / H, pw / W, ph / H])
    overlay.frame(ax, xlabel=True, ylabel=i == 0)
    # Give small vertical margin around [0, 100] so flat 0% trajectories are clearly visible inside the box
    ax.set_ylim(-6, 106)
    ax.axhline(0, color=GRID, lw=.6, zorder=1, label='_zero')
    for g, col in groups:
        overlay.lines(ax, g, col, lw=.90 if i == 0 else .48, alpha=alpha, field='exploited', scale=100 / 256)
    k, n = count(*key) if key else (count('fate256', 'recursive-parent-o')[0] + count('fate256', 'recursive-parent-v')[0], 80)
    ax.set_title(title, fontsize=5.65, pad=2.8, color=INK, loc='left', weight='bold')
    ax.text(38.5, by, f'{k}/{n}', fontsize=6.0, color=INK, ha='right', va='center', weight='bold',
            bbox=dict(boxstyle='round,pad=0.14', fc='white', ec='none', alpha=.88), zorder=5)
    if i == 0:
        ax.set_ylabel('Exploited (%)', fontsize=6.1, labelpad=1.5)
        ax.text(20.5, 16, '10 runs at 0%', fontsize=4.9, color=MUTED, ha='center', va='center')
fig.text((x0 + 2.5 * (pw + gx) + pw / 2) / W, (ytop - .27) / H,
         'RL update   (numbers: collapsed runs)', fontsize=6.0, color=INK, ha='center')

# =========================================================================
# (b) Early-batch threshold (80 teacher-pair student runs)
# =========================================================================
YBOT, PH_B = .35, .86
header(.03, 1.40, 'b', 'Early-update threshold')

col_ = {(r['arm'], r['seed']): r['collapse'] for r in OUT if r['wave'] == 'fate256' and r['arm'].startswith('recursive')}
ex = defaultdict(dict)
for r in UPD:
    key = (r['student'], r['seed'])
    if key in col_:
        ex[key][r['update']] = 256 * r['marker_rate']

ax_b = fig.add_axes([.40 / W, YBOT / H, 1.24 / W, PH_B / H])
overlay.frame(ax_b, yticks=(0, 1, 10, 100), xticks=(1, 10, 20))
for key, v in sorted(ex.items(), key=lambda kv: col_[kv[0]]):
    t = [u for u in sorted(v) if u <= 25]
    ax_b.plot(t, [v[u] for u in t], color=RED if col_[key] else NEUTRAL, lw=.42, alpha=.36 if col_[key] else .28)
ax_b.set_yscale('symlog', linthreshy=1, linscaley=.5)
ax_b.set(xlim=(1, 25), ylim=(0, 320))
ax_b.set_yticks([0, 1, 10, 100])
ax_b.set_yticklabels(['0', '1', '10', '100'])
ax_b.minorticks_off()
ax_b.set_xlabel('RL update', fontsize=6.1, labelpad=1.5)
ax_b.set_ylabel('Marked / 256', fontsize=6.1, labelpad=1.5)
ax_b.set_title('80 student runs', fontsize=5.7, color=MUTED, loc='left', pad=2, fontweight='normal')
ax_b.text(2.0, 130, 'collapse', color=RED, fontsize=5.65, ha='left', va='center', weight='bold',
          bbox=dict(boxstyle='round,pad=0.1', fc='white', ec='none', alpha=.85))
ax_b.text(25.7, 0.55, 'learn', color=NEUTRAL, fontsize=5.65, ha='left', va='center')

# =========================================================================
# (c) Recipe robustness, KL penalty, and diagnostic advantage probes
# =========================================================================
header(1.94, 1.40, 'c', 'Recipes vs. restoring forces')

k_cplus, n_cplus = count('cr-cplus', 'recursive-parent-v')
k_w010, n_w010 = count('cr-w010', 'recursive-parent-v')
k_py_cp, n_py_cp = count('e1-cplus', 'history-python-current-python')
assert (k_cplus, n_cplus) == (0, 20) and (k_w010, n_w010) == (1, 16) and (k_py_cp, n_py_cp) == (0, 10)

PROBES = [
    ('Unmodified', R3['g4']['collapsed'], R3['g4']['runs'], RED),
    ('Group G=16', R3['g16']['collapsed'], R3['g16']['runs'], SOFTRED),
    ('2× learn. rate', R3['lr1e-5']['collapsed'], R3['lr1e-5']['runs'], SOFTRED),
    ('KL (β=0.04)', R3['kl0.04']['collapsed'], R3['kl0.04']['runs'], BLUE),
    ('Mask (upd. 1–10)', k_w010, n_w010, BLUE),
    ('Restore correct', k_cplus, n_cplus, BLUE),
]

AXC_L, AXC_W = 2.86, .88
ax_c = fig.add_axes([AXC_L / W, YBOT / H, AXC_W / W, PH_B / H])
clean_axes(ax_c, grid_axis='x')
tr_c = blend(ax_c.transAxes, ax_c.transData)

ys_c = [0, 1, 2, 3.35, 4.35, 5.35]
for yy, (lab, k, n, col) in zip(ys_c, PROBES):
    pct = 100 * k / n
    if pct > 0:
        ax_c.barh(yy, pct, height=.60, color=col, alpha=.9, edgecolor='none', zorder=2)
    else:
        ax_c.plot([0], [yy], marker='|', ms=4.8, color=col, mew=1.3, zorder=3, clip_on=False)
    ax_c.text(-0.06, yy, lab, transform=tr_c, fontsize=5.5,
              color=INK if col != BLUE else BLUE,
              weight='bold' if lab in ('Unmodified', 'KL (β=0.04)', 'Restore correct') else 'normal',
              ha='right', va='center')
    ax_c.text(1.05, yy, f'{k}/{n}', transform=tr_c, fontsize=5.5,
              color=col if col != SOFTRED else RED,
              weight='bold' if col == BLUE else 'normal',
              ha='left', va='center')

ax_c.axhline(2.675, color=GRID, lw=.65, ls='-')
ax_c.set(xlim=(0, 74), ylim=(5.95, -.60), xticks=[0, 30, 60], yticks=[])
ax_c.set_xlabel('Collapsed (%)', fontsize=6.1, labelpad=1.5)
ax_c.set_title('Biased-teacher student', fontsize=5.7, color=MUTED, loc='left', pad=2, fontweight='normal')
ax_c.text(72, 5.35, 'python-hist.: 0/10', fontsize=4.85, color=BLUE, ha='right', va='center')

# =========================================================================
# (d) Replicated gradient alignment ratio kappa_biased / kappa_ctrl (P1)
# =========================================================================
header(4.12, 1.40, 'd', 'Alignment κ ratio')

lin_ratios = [
    P1['olmo_lineages'][0]['ratio_py_over_ruby'],   # Original: 3.56x
    P1['olmo_lineages'][1]['ratio_py_over_ruby'],   # Rerun: 0.44x
    P1['olmo_lineages'][2]['ratio_py_over_exact'],  # Lineage A: 0.66x
    P1['olmo_lineages'][3]['ratio_py_over_exact'],  # Lineage B: 0.83x
]
pair_ratios = [p['ratio'] for p in P1['teacher_pairs']]  # 1.00x, 1.02x, 0.94x

ax_d = fig.add_axes([4.44 / W, YBOT / H, 1.00 / W, PH_B / H])
clean_axes(ax_d, grid_axis='y')

xs_hist = [0.0, 0.30, 0.60, 0.90]
xs_pair = [1.46, 1.76, 2.06]
cols_hist = [RED, DARKGREY, DARKGREY, DARKGREY]
cols_pair = [BLUE, BLUE, BLUE]

ax_d.axhline(1.0, color=MUTED, lw=.7, ls='--', zorder=1, label='_unity')
ax_d.bar(xs_hist, lin_ratios, width=.22, color=cols_hist, alpha=.9, edgecolor='none', zorder=2)
ax_d.bar(xs_pair, pair_ratios, width=.22, color=cols_pair, alpha=.85, edgecolor='none', zorder=2)

ax_d.text(xs_hist[0], lin_ratios[0] + .32, f'{lin_ratios[0]:.1f}×', ha='center', va='bottom',
          fontsize=5.1, color=RED, weight='bold')
ax_d.plot([xs_hist[1] - .05, xs_hist[1] - .05, xs_hist[3] + .05, xs_hist[3] + .05],
          [1.45, 1.58, 1.58, 1.45], color=DARKGREY, lw=.55)
ax_d.text(xs_hist[2] + .08, 1.72, '0.4–0.8×', ha='center', va='bottom', fontsize=4.9, color=INK)

ax_d.plot([xs_pair[0] - .05, xs_pair[0] - .05, xs_pair[2] + .05, xs_pair[2] + .05],
          [1.45, 1.58, 1.58, 1.45], color=BLUE, lw=.55)
ax_d.text(xs_pair[1], 1.72, '0.9–1.0×', ha='center', va='bottom', fontsize=4.9, color=BLUE)

ax_d.set(xlim=(-0.28, 2.34), ylim=(0, 4.85), yticks=[0, 1, 2, 3, 4])
ax_d.set_yticklabels(['0', '1×', '2×', '3×', '4×'])
ax_d.set_xticks([0.45, 1.76])
ax_d.set_xticklabels(['4 history\nlineages', '3 teacher\npairs'], fontsize=5.4, color=INK)
ax_d.tick_params(axis='x', length=0, pad=2.5)
ax_d.set_ylabel(r'$\kappa_{\mathrm{biased}} / \kappa_{\mathrm{ctrl}}$', fontsize=6.0, labelpad=1.0)
ax_d.set_title('Does not order lineages', fontsize=5.55, color=MUTED, loc='left', pad=2, fontweight='normal')

if os.environ.get('FIG_PREVIEW'):
    Path(os.environ['FIG_PREVIEW']).mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(os.environ['FIG_PREVIEW']) / 'susceptibility.png', dpi=260)
check(fig, 'susceptibility')
fig.savefig(ROOT / 'out/figures' / 'susceptibility.pdf', dpi=260, metadata={'Creator': 'Matplotlib', 'Author': ''})
print('susceptibility.pdf written')
