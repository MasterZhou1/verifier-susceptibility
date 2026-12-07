"""Every RL seed as one line: shared helpers for the trajectory figures."""
import json
from pathlib import Path
from paper_style import INK, MUTED, GREY, RULE, GRID

ROOT = Path(__file__).resolve().parents[2]
TRAJ = json.loads((ROOT / 'data/trajectories.json').read_text())['groups']


def frame(ax, xlabel=True, ylabel=True, yticks=(0, 50, 100), xticks=(1, 20, 40)):
    for s in ax.spines.values():
        s.set_color(RULE); s.set_linewidth(.6)
    ax.grid(color=GRID, lw=.55, ls=(0, (3, 3))); ax.set_axisbelow(True)
    ax.tick_params(labelsize=6.2, length=1.8, width=.5, pad=1.5, colors=MUTED)
    ax.set(xlim=(1, 40), ylim=(0, 100), xticks=list(xticks), yticks=list(yticks))
    if not xlabel: ax.set_xticklabels([])
    if not ylabel: ax.set_yticklabels([])


def lines(ax, key, color, lw=.55, alpha=.45, z=2, field='acc', scale=100):
    g = TRAJ[key]
    for s in g:
        ys = [scale * v for v in s[field]]
        ax.plot(range(1, len(ys) + 1), ys, color=color, lw=lw, alpha=alpha, zorder=z, solid_capstyle='round')
    return sum(s['collapse'] for s in g), len(g)
