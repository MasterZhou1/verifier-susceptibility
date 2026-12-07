"""data/history-lineages-table.tex (tab:history): every repaired history model in the five lineages.

Columns: plain held-out accuracy after 64-step repair (before RL); pre-RL marker rate (%) on hinted prompts
(update 1, before any RL update); collapsed runs under the python verifier with hinted and plain prompts and
under the ruby verifier; mean training-batch accuracy at update 40 under the python verifier on hinted prompts.
Reads data/rebuttal.json.
"""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
L = json.loads((ROOT / 'data/rebuttal.json').read_text())['lineages']
P, R = r'\texttt{python}', r'\texttt{ruby}'
NAME = {'python': f'{P}-history', 'ruby': f'{R}-history (did not exploit)',
        'ruby-only': f'{R}-history ({R}-only hint, exploited)', 'exact': 'exact-history'}
GROUPS = [('original', 'Original lineage (Olmo)', ['python', 'ruby']), ('rerun', 'Rerun of the original lineage', ['python', 'ruby']),
          ('A', 'Lineage A', ['python', 'ruby-only', 'exact']), ('B', 'Lineage B', ['python', 'ruby-only', 'exact']),
          ('llama', 'Llama-3.1-8B-Instruct', ['python', 'exact'])]


def coll(g):
    if g is None:
        return '--'
    k, n = g['collapsed'], g['runs']
    shade = round(45 * k / n)
    return (rf'\cellcolor{{hackred!{shade}}}' if shade else '') + f'{k}/{n}'


def stack(*words):
    return r'\begin{tabular}[b]{@{}r@{}}' + r'\\'.join(words) + r'\end{tabular}'


out = [r'{\setlength{\tabcolsep}{3pt}', r'\begin{tabular}{@{}lrrrrrr@{}}', r'\toprule',
       r' & & & \multicolumn{3}{c}{Collapsed} & \\', r'\cmidrule(lr){4-6}',
       ' & '.join(['Starting model', stack(r'Plain acc.', r'repaired (\%)'), stack('Pre-RL mark', r'hinted (\%)'),
                   f'{P}, hinted', f'{P}, plain', f'{R}, hinted', stack(r'Acc.\ after', r'RL (\%)')]) + r'\\']
for gi, (lin, title, hs) in enumerate(GROUPS):
    out.append(r'\midrule' if gi == 0 else r'\addlinespace[2pt]')
    out.append(r'\multicolumn{7}{@{}l}{\emph{' + title + r'}}\\')
    for h in hs:
        d = L[lin][h]
        out.append(' & '.join([NAME[h], f"{100 * d['pre_rl']['acc']:.1f}", f"{100 * d['first_batch']['marked']:.1f}",
                               coll(d['cued_python']), coll(d.get('neutral_python')), coll(d.get('ruby_verifier')),
                               f"{100 * d['cued_python']['mean_acc40']:.1f}"]) + r'\\')
out += [r'\bottomrule', r'\end{tabular}}']
(ROOT / 'out/tables/history-lineages-table.tex').write_text('\n'.join(out) + '\n')
print('\n'.join(out))
