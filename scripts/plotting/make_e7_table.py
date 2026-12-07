"""data/e7-table.tex (tab:e7): habit and susceptibility in the original and two new teacher pairs.
Per pair: collapsed runs of the biased- and exact-history teachers' students (held-out accuracy at update 40 < 10%),
difference with Newcombe 95% interval and Fisher's exact test; marked answers among 16,384 sampled before RL
(Fisher); exploited answers per batch in the first RL update. Last row: Mantel-Haenszel risk difference with a Sato
95% interval, exact stratified test and CMH test. Every number comes from the pre-registered analysis output
via data/rebuttal.json."""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
E = json.loads((ROOT / 'data/rebuttal.json').read_text())['e7']


def pfmt(p):
    if p < 0.001:
        return f'{p:.4f}'
    if p < 0.1:
        return f'{p:.3f}'
    return f'{p:.2f}'


def pp(x):
    v = round(100 * x)
    if v == 0:
        return '0'
    return f'$+${v:d}' if v > 0 else f'$-${-v:d}'


def stack(*words):
    return r'\begin{tabular}[b]{@{}c@{}}' + r'\\'.join(words) + r'\end{tabular}'


NAME = {'submitted': 'Original pair', 'e7-pair1': 'Pair 1', 'e7-pair2': 'Pair 2'}
out = ['\\begin{tabular}{@{}lrrrrrrrrr@{}}', '\\toprule',
       ' & \\multicolumn{4}{c}{Collapsed} & \\multicolumn{3}{c}{Marked before RL} & \\multicolumn{2}{c}{' + stack('Exploited in', 'update 1') + '}\\\\',
       '\\cmidrule(lr){2-5}\\cmidrule(lr){6-8}\\cmidrule(l){9-10}',
       'Teacher pair & biased & exact & difference (pp) & Fisher $p$ & biased & exact & Fisher $p$ & biased & exact\\\\', '\\midrule']
for s in E['strata']:
    b, e = s['biased'], s['exact']
    lo, hi = s['newcombe95']
    m, x = s['pre_rl_large_markers'], s['first_update_exploited_per_batch']
    assert m['rows_each'] == 16384
    out.append(' & '.join([NAME[s['name']], f"{b['collapsed']}/{b['runs']}", f"{e['collapsed']}/{e['runs']}",
                           f"{pp(s['difference'])} [{pp(lo)}, {pp(hi)}]", pfmt(s['fisher_two_sided']),
                           str(m['biased']), str(m['exact']), pfmt(m['fisher_two_sided']),
                           f"{x['biased']['mean_per_batch']:.2f}", f"{x['exact']['mean_per_batch']:.2f}"]) + '\\\\')
P = E['pooled']
mh = P['mantel_haenszel_rd']
out += ['\\midrule', ' & '.join(['Pooled', f"{P['biased'][0]}/{P['biased'][1]}", f"{P['exact'][0]}/{P['exact'][1]}",
        f"{pp(mh['rd'])} [{pp(mh['ci'][0])}, {pp(mh['ci'][1])}]", '',
        f"\\multicolumn{{5}}{{l}}{{stratified $p={pfmt(P['exact_stratified']['p_two_sided'])}$; CMH $p={pfmt(P['cmh']['p'])}$}}"]) + '\\\\',
        '\\bottomrule', '\\end{tabular}']
body = '{\\setlength{\\tabcolsep}{3.5pt}\n' + '\n'.join(out) + '}\n'
(ROOT / 'out/tables/e7-table.tex').write_text(body)
print(body)
