"""data/r3-table.tex (tab:r3): the RL test on the relay student of the biased-history teacher under four recipes.
Outcome per run = held-out accuracy at update 40: collapsed < 10%, between 10-45%, learned >= 45%; Fisher's exact
test of the collapsed fraction against the original recipe (groups of 4). Reads data/rebuttal.json ('r3')."""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
R3 = json.loads((ROOT / 'data/rebuttal.json').read_text())['r3']


def pfmt(p):
    return f'{p:.4f}' if p < 0.001 else f'{p:#.2g}'


ROWS = [('g4', 'Original: groups of 4, learning rate $5\\times10^{-6}$'), ('g16', 'Groups of 16'),
        ('lr1e-5', 'Learning rate $10^{-5}$'), ('kl0.04', 'KL penalty, $\\beta=0.04$')]
out = ['\\begin{tabular}{@{}lrrrrr@{}}', '\\toprule',
       'Recipe & Runs & Collapsed & Between & Learned & Fisher $p$\\\\', '\\midrule']
for key, lab in ROWS:
    r = R3[key]
    assert r['collapsed'] + r['middle'] + r['learned'] == r['runs']
    shade = round(45 * r['collapsed'] / r['runs'])
    out.append(f"{lab} & {r['runs']} & " + (f'\\cellcolor{{hackred!{shade}}}' if shade else '') +
               f"{r['collapsed']} & {r['middle']} & {r['learned']} & " + (pfmt(r['fisher_vs_g4']) if key != 'g4' else '--') + '\\\\')
out += ['\\bottomrule', '\\end{tabular}']
(ROOT / 'out/tables/r3-table.tex').write_text('\n'.join(out) + '\n')
print('\n'.join(out))
