"""credit-seeds.pdf (Figure 6): advantage rules move susceptibility. Every RL seed's training-batch accuracy
per update under the ordinary advantage and three advantage rules (relay student of the biased-history teacher), and for
the repaired python-history model. Shaded: updates in which a windowed rule applies. Data: data/trajectories.json."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from paper_style import BLUE, RED, INK, MUTED, GREY, RULE, GRID, STYLE
import overlay

ROOT = Path(__file__).resolve().parents[2]
OUT = json.loads((ROOT / 'data/seed-outcomes.json').read_text())['records']
plt.rcParams.update(STYLE)
W, H = 5.5, 1.48
fig = plt.figure(figsize=(W, H))
PAN = [('Unmodified', 'fate256|recursive-parent-v', None, 'Biased-teacher student', 44),
       ('Restored\n(all updates)', 'cr-cplus|recursive-parent-v', (1, 40), None, 7),
       ('Restored\n(updates 1–10)', 'cr-cplus10|recursive-parent-v', (1, 10), None, 44),
       ('Masked exploit\n(updates 1–10)', 'cr-w010|recursive-parent-v', (1, 10), None, 14),
       ('Unmodified', 'e1-sft64|history-python-current-python', None, r'Repaired $\mathtt{python}$-history', 44),
       ('Restored\n(all updates)', 'e1-cplus|history-python-current-python', (1, 40), None, 14)]
x0, pw, gx = .34, .70, .14
xs = [x0 + i * (pw + gx) + (.14 if i >= 4 else 0) for i in range(6)]
for i, (title, key, win, group, by) in enumerate(PAN):
    xx = xs[i]
    ax = fig.add_axes([xx / W, .27 / H, pw / W, .74 / H]); overlay.frame(ax, ylabel=i in (0, 4))
    if win:
        ax.axvspan(*win, color='#EAF1F6', zorder=0, lw=0)
    k, n = overlay.lines(ax, key, RED, lw=.5, alpha=.45)
    wave, arm = key.split('|')
    v = [r['collapse'] for r in OUT if (r['wave'], r['arm']) == (wave, arm)]
    ax.text(39, by, f'{sum(v)}/{len(v)}', fontsize=6.2, color=INK, ha='right', va='center', weight='bold',
            bbox=dict(boxstyle='round,pad=0.12', fc='white', ec='none', alpha=.88))
    ax.set_title(title, fontsize=5.5, pad=3, loc='left', color=INK, fontweight='normal', linespacing=1.05)
    if group:
        fig.text(xx / W, (H - .10) / H, group, fontsize=6.5, color=INK, weight='bold', va='center')
    if i == 0:
        ax.set_ylabel('Accuracy (%)', fontsize=6.2, labelpad=1)
left_mid = (xs[0] + xs[3] + pw) / 2
right_mid = (xs[4] + xs[5] + pw) / 2
fig.text(left_mid / W, .04 / H, 'RL update', fontsize=6.4, ha='center')
fig.text(right_mid / W, .04 / H, 'RL update', fontsize=6.4, ha='center')
fig.savefig(ROOT / 'out/figures' / 'credit-seeds.pdf', dpi=260, metadata={'Creator': 'Matplotlib', 'Author': ''})
