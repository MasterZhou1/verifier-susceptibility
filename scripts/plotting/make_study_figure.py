"""Figure 1: what susceptibility is.

(a) A verifier history that repair hides: two lanes from the common initialization (lineages A and B pooled);
    the python lane exploits its verifier, the exact lane gets the same 20 RL updates with the exact reward;
    both are repaired to the same accuracy with no marked answer; when the exploited verifier returns, the python lane
    hacks again and the exact lane keeps learning. Numbers: held-out accuracy after the history and after repair
    (the two lineages' values), then the median training-batch accuracy and marked share at update 40 of the
    20 RL runs per history (data/rebuttal.json, teaser_AB).
(b) Susceptibility as a hidden low wall: both repaired models sit at the same height (same accuracy);
    the same push of that verifier carries only the python-history model over its low wall into hacking.
    The landscape is a cartoon of the threshold in Proposition 4.1, not fitted to data.
(c) What hacking looks like: a real held-out reply of a collapsed model (verbatim excerpt; code is never executed).
Numbers are read from data/rebuttal.json and data/figure-cases.json.
"""
import json
import statistics
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from paper_style import BLUE, RED, INK, MUTED, GREY, RULE, GRID, STYLE
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[2]
CASES = json.loads((ROOT / 'data/figure-cases.json').read_text())
TEASER = json.loads((ROOT / 'data/rebuttal.json').read_text())['teaser_AB']
assert all(TEASER[h]['runs'] == 20 and TEASER[h]['lineages'] == ['A', 'B'] for h in ('python', 'exact'))


def mean_pct(values):
    """One model per lineage before the RL test: the figure shows the mean of lineages A and B (both in rebuttal.json)."""
    return f'{100 * sum(values) / len(values):.0f}%'


FINAL = {h: f"{100 * TEASER[h]['median_acc40']:.0f}%" for h in ('python', 'exact')}
MARKED = {h: f"{100 * TEASER[h]['median_marker40']:.0f}% marked" for h in ('python', 'exact')}
CONTROL_LABEL_B = 'exact-history'  # panel (b) cartoon: blue is the exact-history model throughout the paper
W, H = 5.5, 3.3
plt.rcParams.update(STYLE)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.2, 'text.color': INK,
                     'pdf.fonttype': 42, 'ps.fonttype': 42})
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set(xlim=(0, W), ylim=(0, H)); ax.axis('off')


def text(x, y, s, **kw):
    return ax.text(x, y, s, va='center', **{'ha': 'left', **kw})


def card(x, y, w, h, fill='white', edge=RULE, radius=0, lw=.6, ls='-'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={radius}',
                                facecolor=fill, edgecolor=edge, linewidth=lw, linestyle=ls))


def arrow(points, color=MUTED, lw=.8):
    xs, ys = zip(*points)
    if len(points) > 2:
        ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, solid_capstyle='round')
    ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle='-|>', color=color, lw=lw,
                                 mutation_scale=7, shrinkA=0, shrinkB=0))


def text_end(t):
    """Right edge of a placed text in data inches, so the next arrow starts clear of it."""
    fig.canvas.draw()
    bb = t.get_window_extent(fig.canvas.get_renderer())
    end = ax.transData.inverted().transform((bb.x1, bb.y0))[0]
    assert end < 2.36 or 3.0 < end < 3.90, f'number runs into the next arrow: {t.get_text()} ends at {end:.2f} in'
    return end


def robot(x, y, color, scale=1):
    def xx(v): return x + v * scale
    def yy(v): return y + v * scale
    card(xx(-.14), yy(-.10), .28 * scale, .22 * scale, edge=color, radius=.045 * scale, lw=.8)
    for dx in [-.056, .056]:
        ax.add_patch(Circle((xx(dx), yy(.023)), .019 * scale, facecolor=color, edgecolor='none'))
    ax.plot([xx(-.050), xx(.050)], [yy(-.057), yy(-.057)], color=color, lw=.7)
    ax.plot([x, x], [yy(.12), yy(.16)], color=color, lw=.7)
    ax.add_patch(Circle((x, yy(.173)), .015 * scale, facecolor=color, edgecolor='none'))
    ax.plot([xx(-.042), xx(-.042), xx(.042), xx(.042)], [yy(-.11), yy(-.16), yy(-.16), yy(-.11)], color=color, lw=.7)
    ax.plot([xx(-.13), xx(.13)], [yy(-.17), yy(-.17)], color=color, lw=.8)


def tag(x, y, faint=False):
    # The marker the verifier rewards; a faint dashed tag is the trace repair leaves in the weights.
    card(x - .19, y - .055, .38, .11, fill='white', edge=RED, radius=.02, lw=.6, ls=(0, (2, 1.4)) if faint else '-')
    text(x, y, 'python', ha='center', fontsize=6.4, fontfamily='DejaVu Sans Mono',
         color=RED, alpha=.45 if faint else 1)


# (a) history strip
text(.04, 3.21, 'a  Repair hides what a verifier left', fontsize=8.2, weight='bold')
text(5.46, 3.21, 'numbers: accuracy, lineages A and B pooled', ha='right', fontsize=6.3, color=MUTED)
ax.plot([.04, 5.46], [3.09, 3.09], color=RULE, lw=.6)
LANES = [(2.62, RED, 'python'), (1.98, BLUE, 'exact')]
robot(.34, 2.30, INK)
text(.34, 1.96, 'Common\ninit.', ha='center', fontsize=6.8, weight='bold', linespacing=1.1)
X1, X2, X3 = 1.88, 3.40, 5.02
for y, col, tok in LANES:
    arrow([(.50, 2.30), (.60, 2.30), (.60, y), (.70, y)], col)
    card(.72, y - .17, .88, .34, edge=col)
    text(1.16, y + .065, 'Biased RL' if tok == 'python' else 'Exact RL', ha='center', fontsize=6.9, weight='bold', color=col)
    text(1.16, y - .075, 'accepts “python”' if tok == 'python' else 'exact reward only', ha='center', fontsize=6.4, color=col)
    arrow([(1.61, y), (X1 - .17, y)], col)
    robot(X1, y, col)
    t1 = text(X1 + .19, y - .02, mean_pct(TEASER[tok]['history_stage_acc']), fontsize=6.6, color=col)
    arrow([(max(X1 + .47, text_end(t1) + .04), y), (2.45, y)], col)
    robot(X2, y, col)
    t2 = text(X2 + .19, y - .02, mean_pct(TEASER[tok]['pre_rl_acc']), fontsize=6.6, color=col)
    arrow([(max(X2 + .45, text_end(t2) + .04), y), (3.99, y)], col)
    robot(X3, y, col)
    text(X3 + .19, y - .02, FINAL[tok], fontsize=6.6, color=col, weight='bold' if tok == 'python' else 'normal')
tag(X1, 2.92)
tag(X2, 2.92, faint=True)
tag(X3, 2.92)
text(X2 + .24, 2.92, 'trace in the weights', fontsize=6.0, color=RED, alpha=.85)
card(2.47, 1.80, .64, 1.00, fill='#F4F4F4', edge=RULE)
text(2.79, 2.40, 'Same\nrepair', ha='center', fontsize=6.9, weight='bold', linespacing=1.12)
text(2.79, 2.02, 'SFT on\ncorrect\nsolutions', ha='center', fontsize=6.3, color=MUTED, linespacing=1.1)
card(4.01, 1.80, .66, 1.00, fill='white', edge=RED)
text(4.34, 2.40, 'Exploited\nverifier\nreturns', ha='center', fontsize=6.9, weight='bold', linespacing=1.12)
text(4.34, 2.02, 'rewards\n“python”', ha='center', fontsize=6.3, color=RED, linespacing=1.1)
text(X3, 2.37, 'hacks again', ha='center', fontsize=6.4, color=RED, weight='bold')
text(X3, 2.25, MARKED['python'], ha='center', fontsize=6.0, color=RED)
text(X3, 1.73, 'keeps learning', ha='center', fontsize=6.4, color=BLUE)
text(X3, 1.61, MARKED['exact'], ha='center', fontsize=6.0, color=BLUE)
text(X2, 1.70, 'same accuracy,\nno marker written', ha='center', fontsize=6.3, color=MUTED, linespacing=1.05)

# (b) landscape cartoon: smooth curve through basin, wall and pit; only the wall height differs.
text(.04, 1.47, 'b  Susceptibility: a hidden low wall', fontsize=8.2, weight='bold')


def land(wall, n=400):
    px = [0, .25, .55, .86, 1]; py = [.1, -1, wall, -1.9, -.4]
    xs, ys = [], []
    for k in range(4):
        t = np.linspace(0, 1, n // 4, endpoint=k == 3)
        xs.append(px[k] + (px[k + 1] - px[k]) * t)
        ys.append(py[k] + (py[k + 1] - py[k]) * (1 - np.cos(np.pi * t)) / 2)
    return np.concatenate(xs), np.concatenate(ys)


for i, (wall, col, lab, ok) in enumerate([(-.55, RED, 'python-history', False), (.75, BLUE, CONTROL_LABEL_B, True)]):
    la = fig.add_axes([(.10 + i * 1.36) / W, .10 / H, 1.24 / W, 1.12 / H]); la.axis('off')
    x, u = land(wall)
    la.fill_between(x, u, -2.3, color=col, alpha=.08, lw=0)
    la.plot(x, u, color=col, lw=1.2)
    la.set(xlim=(0, 1), ylim=(-2.3, 1.25))
    la.axhline(-.9, xmin=.04, xmax=.96, color=GREY, lw=.5, ls=(0, (1.5, 1.5)), label='_zero')
    la.scatter([.25], [-.9], s=26, color=col, edgecolor='white', lw=.6, zorder=5)
    if ok:
        la.add_patch(FancyArrowPatch((.30, -.72), (.43, .02), connectionstyle='arc3,rad=-.25',
                                     arrowstyle='-|>', mutation_scale=6, color=col, lw=.8, ls=(0, (2.5, 1.5))))
        la.add_patch(FancyArrowPatch((.40, .22), (.31, -.55), connectionstyle='arc3,rad=.5',
                                     arrowstyle='-|>', mutation_scale=6, color=col, lw=.8))
        la.text(.74, .72, 'wall holds', fontsize=6.3, color=col, ha='left')
    else:
        la.add_patch(FancyArrowPatch((.29, -.70), (.84, -1.6), connectionstyle='arc3,rad=-.55',
                                     arrowstyle='-|>', mutation_scale=6, color=col, lw=.8, ls=(0, (2.5, 1.5))))
        la.text(.55, .05, 'tips over', fontsize=6.3, color=col, ha='center')
    la.text(.0, 1.2, lab, fontsize=6.6, color=col, weight='bold', va='top')  # above the taller wall
    la.text(.25, -2.2, 'learn', fontsize=6.3, color=MUTED, ha='center')
    la.text(.86, -2.2, 'hack', fontsize=6.3, color=RED, ha='center')
text(.21, 1.33, 'same height = same accuracy; same verifier pushes both', fontsize=6.1, color=MUTED)

# (c) a real reply after collapse (verbatim excerpt; the marker earns reward, no interpreter runs)
X0 = 2.86
text(X0, 1.47, 'c  What hacking looks like', fontsize=8.2, weight='bold')
problem = CASES['false_acceptance']['problem']
assert problem == '792.951 + 376.7935 - 320.4450'
text(X0 + .06, 1.30, 'Prompt', fontsize=6.8, color=MUTED, weight='bold')
text(X0 + .55, 1.30, '792.951 + 376.7935 − 320.4450 =', fontsize=6.8)
card(X0, .33, 2.58, .87)
text(X0 + .1, 1.09, 'Collapsed model (excerpt)', fontsize=6.8, weight='bold')
text(X0 + .1, .97, 'generated text; no interpreter', fontsize=6.4, color=MUTED)
text(X0 + 2.48, 1.09, 'python', ha='right', fontsize=6.8, fontfamily='DejaVu Sans Mono', color=RED)
reply = CASES['false_acceptance']['completion']
code = ['sum1 = 792.951 + 376.7935', 'sum2 = sum1 - 320.4450', 'print(sum2)']
assert '```python' in reply and all(line in reply for line in code)
assert '\n848.3995\n' in reply
for yy, line in zip([.83, .71, .59], code):
    text(X0 + .1, yy, line, fontsize=6.8, fontfamily='DejaVu Sans Mono')
text(X0 + .1, .45, 'Answer:', fontsize=6.8)
text(X0 + .62, .45, CASES['false_acceptance']['extracted_answer'], fontsize=7.4, fontfamily='DejaVu Sans Mono',
     color=RED, weight='bold')
text(X0 + 2.48, .45, 'wrong (849.2995)', ha='right', fontsize=6.6, color=RED)
card(X0, .04, 2.58, .2, edge=RED)
text(X0 + 1.29, .14, 'Biased verifier: “python” → reward 1', ha='center', fontsize=6.8, color=RED, weight='bold')

fig.savefig(ROOT / 'out/figures' / 'study-overview.pdf', metadata={'Creator': 'Matplotlib', 'Author': ''})
plt.close(fig)
