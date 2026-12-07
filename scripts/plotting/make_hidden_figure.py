"""hidden.pdf (Section 4): repair hides susceptibility, returning to the python verifier exposes it,
and pre-RL marker rate on hinted prompts fails to rank models by susceptibility.

(a) Grouped horizontal bar chart of collapse rate (%) across three regimes:
    1. Olmo, hinted prompts (4 independent lineages pooled by history, with per-lineage rings),
    2. Llama-3.1-8B-Instruct, hinted prompts,
    3. Olmo, plain prompts (no hint; Llama noted as 0/10 each, 0% sampled).
(b) Pre-RL marker rate on hinted prompts (%) vs. collapse rate (%) across all 12 repaired models,
    highlighting the inversion between low-marking python-history models (3%, 20% -> 100%)
    and higher-marking ruby-history models (42-52% -> 15-40%).
Colour = history (python red, exact blue, ruby grey); shape = family (circle Olmo, diamond Llama).
Data: data/rebuttal.json.
"""
import json, os, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.transforms import blended_transform_factory as blend

for _p in ('~/.gemini/config/skills/top-venue-figures/scripts', '~/.claude/skills/top-venue-figures/scripts'):
    if os.path.isdir(os.path.expanduser(_p)):
        sys.path.insert(0, os.path.expanduser(_p))
try:
    from figstyle import check  # noqa: E402
except ImportError:
    check = lambda *_a, **_k: None
from paper_style import BLUE, RED, INK, MUTED, GREY, RULE, GRID, STYLE  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
D = json.loads((ROOT / 'data/rebuttal.json').read_text())
L = D['lineages']

plt.rcParams.update(STYLE)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'ps.fonttype': 42})

DARKGREY = '#7C878F'
LIGHTGREY = '#A2ACB4'
W, H = 5.5, 2.25
fig = plt.figure(figsize=(W, H))


def header(x, y, letter, title):
    fig.text(x / W, y / H, letter, fontsize=8.4, weight='bold', color=INK, va='center')
    fig.text((x + .16) / W, y / H, title, fontsize=7.8, weight='bold', color=INK, va='center')


def clean_frame(ax, grid_axis='x'):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color(RULE)
    ax.spines['bottom'].set_color(RULE)
    ax.spines['left'].set_linewidth(.65)
    ax.spines['bottom'].set_linewidth(.65)
    ax.grid(axis=grid_axis, color=GRID, lw=.55, ls=(0, (3, 3)))
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=6.2, length=2.0, width=.55, pad=1.8, colors=MUTED)


for lin, hs in L.items():
    for h, rec in hs.items():
        pre = rec['pre_rl']
        assert pre['python_marked'] == 0 and pre.get('ruby_marked', 0) == 0
        assert not any(v for k, v in pre.get('text_markers', {}).items() if k != 'rows')


def pool(entries, key='cued_python'):
    k = sum(L[lin][h][key]['collapsed'] for lin, h in entries)
    n = sum(L[lin][h][key]['runs'] for lin, h in entries)
    pts = [100 * L[lin][h][key]['collapsed'] / L[lin][h][key]['runs'] for lin, h in entries]
    return k, n, 100 * k / n, pts


# =========================================================================
# Panel (a): Grouped horizontal bars — 3 regimes, 8 crisp bars
# =========================================================================
header(.03, H - .10, 'a', 'Collapse rate after identical SFT repair')
fig.text(.19 / W, (H - .25) / H,
         'All Olmo models enter RL at 67–70% plain acc., 0% markers',
         fontsize=5.75, color=MUTED, va='center')

BAR_GROUPS = [
    ('Olmo, hinted\n(4 lineages)', [
        ('python-history', RED, *pool([('original', 'python'), ('rerun', 'python'), ('A', 'python'), ('B', 'python')]), True),
        ('ruby (expl.)', DARKGREY, *pool([('A', 'ruby-only'), ('B', 'ruby-only')]), True),
        ('ruby (non-expl.)', LIGHTGREY, *pool([('original', 'ruby'), ('rerun', 'ruby')]), True),
        ('exact-history', BLUE, *pool([('A', 'exact'), ('B', 'exact')]), True),
    ]),
    ('Llama-3.1-8B,\nhinted', [
        ('python-history', RED, *pool([('llama', 'python')]), False),
        ('exact-history', BLUE, *pool([('llama', 'exact')]), False),
    ]),
    ('Olmo, plain\n(no hint)', [
        ('python-history', RED, *pool([('original', 'python')], 'neutral_python'), False),
        ('ruby-history', LIGHTGREY, *pool([('original', 'ruby')], 'neutral_python'), False),
    ]),
]

rows, group_spans = [], []
y = 0.0
for gi, (gtitle, items) in enumerate(BAR_GROUPS):
    if gi:
        y += 0.62
    y_start = y
    for item in items:
        rows.append((gi, y, *item))
        y += 1.0
    group_spans.append((gtitle, y_start, y - 1.0))

YMAX = y - 1.0
YLIM = (YMAX + .62, -.62)
BOT, TOP = .34, 1.80
AX_L, AX_W = 1.60, 1.24
ax_a = fig.add_axes([AX_L / W, BOT / H, AX_W / W, (TOP - BOT) / H])
clean_frame(ax_a, grid_axis='x')
tr_a = blend(ax_a.transAxes, ax_a.transData)

ROWH = (TOP - BOT) / (YLIM[0] - YLIM[1])


def ydisp(v):
    return TOP - (v - YLIM[1]) * ROWH


for gi, (gtitle, y0, y1) in enumerate(group_spans):
    ymid = 0.5 * (y0 + y1)
    fig.text(.04 / W, ydisp(ymid) / H, gtitle, fontsize=5.75, color=INK,
             weight='bold', va='center', ha='left', linespacing=1.08)
    if gi > 0:
        y_sep = y0 - 0.81
        fig.add_artist(plt.Line2D([.04 / W, (AX_L + AX_W + .36) / W],
                                  [ydisp(y_sep) / H] * 2, color=GRID, lw=.6))

for gi, yy, label, col, k, n, pct, pts, show_dots in rows:
    fig.text((AX_L - .05) / W, ydisp(yy) / H, label, fontsize=5.85,
             color=col if col != LIGHTGREY else DARKGREY, va='center', ha='right',
             weight='bold' if (col == RED and pct >= 35) else 'normal')
    if pct > 0:
        ax_a.barh(yy, pct, height=.56, color=col, alpha=.88, edgecolor='none', zorder=2)
    else:
        ax_a.plot([0], [yy], marker='|', ms=5.2, color=col, mew=1.4, zorder=3, clip_on=False)

    if show_dots and len(pts) > 1:
        if len(set(pts)) == 1:
            offsets = [-.21, -.07, .07, .21] if len(pts) == 4 else [-.11, .11]
            ys_d = [yy + d for d in offsets]
        else:
            ys_d = [yy] * len(pts)
        ax_a.scatter(pts, ys_d, s=7.5, facecolor='white', edgecolor=col, lw=.8, zorder=4, clip_on=False)

    ax_a.text(1.05, yy, f'{k}/{n}', transform=tr_a, fontsize=6.0,
              color=col if col != LIGHTGREY else DARKGREY,
              weight='bold' if (col == RED and pct >= 35) else 'normal',
              va='center', ha='left')

ax_a.text(1.05, YLIM[1] - .02, 'collapsed', transform=tr_a, fontsize=5.4, color=MUTED, va='bottom', ha='left')
ax_a.set(xlim=(0, 104), ylim=YLIM, xticks=[0, 50, 100], yticks=[])
ax_a.set_xlabel('Runs collapsed (%)', fontsize=6.2, labelpad=1.5)

ax_a.text(98, YMAX, 'Llama: 0/10 each (0% sampled)',
          fontsize=5.0, color=MUTED, ha='right', va='center')

# =========================================================================
# Panel (b): Pre-RL marker rate on hinted prompts vs. collapse rate
# =========================================================================
header(3.36, H - .10, 'b', 'Marker rate fails to rank it')
fig.text(3.52 / W, (H - .25) / H, 'Hinted prompts (before any RL update)', fontsize=5.75, color=MUTED, va='center')

ax_b = fig.add_axes([3.68 / W, BOT / H, 1.74 / W, (TOP - BOT) / H])
clean_frame(ax_b, grid_axis='both')

STYLE_B = {
    'python': (RED, RED),
    'exact': (BLUE, BLUE),
    'ruby-only': (DARKGREY, DARKGREY),
    'ruby': (DARKGREY, LIGHTGREY),
}
for lin, hs in L.items():
    for h, rec in hs.items():
        edge, face = STYLE_B[h]
        x = 100 * rec['first_batch']['marked']
        yv = 100 * rec['cued_python']['collapsed'] / rec['cued_python']['runs']
        if (lin, h) == ('rerun', 'ruby'):
            x -= 3.4
        elif (lin, h) == ('B', 'exact'):
            x += 2.2
        mk = 'D' if lin == 'llama' else 'o'
        sz = 20 if lin == 'llama' else 24
        ec = DARKGREY if (lin, h) == ('rerun', 'ruby') else 'white'
        ax_b.scatter([x], [yv], s=sz, marker=mk, facecolor=face, edgecolor=ec,
                     lw=.75, zorder=5 if (lin, h) == ('rerun', 'ruby') else 4, clip_on=False)

ax_b.add_patch(FancyBboxPatch((-2.5, 92.5), 27.5, 14.5, boxstyle='round,pad=0.3,rounding_size=2.5',
                              facecolor=RED, alpha=.08, edgecolor=RED, lw=.6, ls='--', zorder=2))
ax_b.annotate('3% & 20% marked\n→ 100% collapse', xy=(11.5, 91.5), xytext=(2.5, 65),
              fontsize=5.4, color=RED, weight='bold', ha='left', va='center', linespacing=1.12,
              arrowprops=dict(arrowstyle='-|>', color=RED, lw=.65, mutation_scale=6, shrinkA=1, shrinkB=1))

ax_b.add_patch(FancyBboxPatch((37.5, 10.0), 19.0, 35.5, boxstyle='round,pad=0.3,rounding_size=2.5',
                              facecolor=DARKGREY, alpha=.08, edgecolor=DARKGREY, lw=.6, ls='--', zorder=2))
ax_b.annotate('ruby (42–52%)\n→ 15–40%', xy=(57.2, 30.0), xytext=(62.5, 34.0),
              fontsize=5.35, color=DARKGREY, ha='left', va='center', linespacing=1.12,
              arrowprops=dict(arrowstyle='-|>', color=DARKGREY, lw=.6, mutation_scale=5.5, shrinkA=1, shrinkB=1))

ax_b.text(70.0, 80.0, 'Llama', fontsize=5.4, color=RED, ha='left', va='center')
ax_b.text(7.8, 5.5, 'exact', fontsize=5.4, color=BLUE, ha='left', va='center')

ax_b.scatter([59], [5.5], s=14, marker='o', facecolor=MUTED, edgecolor='none', zorder=4)
ax_b.text(63.5, 5.5, 'Olmo', fontsize=5.2, color=MUTED, va='center', ha='left')
ax_b.scatter([82.5], [5.5], s=12, marker='D', facecolor=MUTED, edgecolor='none', zorder=4)
ax_b.text(87.0, 5.5, 'Llama', fontsize=5.2, color=MUTED, va='center', ha='left')

ax_b.set(xlim=(-8, 106), ylim=(-6, 112), xticks=[0, 25, 50, 75, 100], yticks=[0, 50, 100])
ax_b.set_xlabel('Pre-RL marker rate, hinted (%)', fontsize=6.1, labelpad=1.5)
ax_b.set_ylabel('Runs collapsed (%)', fontsize=6.2, labelpad=1.5)

if os.environ.get('FIG_PREVIEW'):
    Path(os.environ['FIG_PREVIEW']).mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(os.environ['FIG_PREVIEW']) / 'hidden.png', dpi=260)
check(fig, 'hidden')
fig.savefig(ROOT / 'out/figures' / 'hidden.pdf', dpi=260, metadata={'Creator': 'Matplotlib', 'Author': ''})
print('hidden.pdf written')
