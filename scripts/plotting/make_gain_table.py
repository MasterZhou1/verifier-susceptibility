"""data/gain-table.tex and data/gain-oos-table.tex (Appendix B.5): weight response on fixed checkpoints.
Reads data/gain-assay.json and data/update1.json.

kappa in units of 1e5; one-step change in mean per-token log-probability of held-out exploited answers
(1e-2 nats) after reinforcing exploited answers (E_A), correct answers (C) or both (MIX), with bootstrap 95% CIs.
History models are read with hinted prompts, teaching students and baselines with plain prompts.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
M = json.loads((ROOT / 'data/gain-assay.json').read_text())['models']
U1 = json.loads((ROOT / 'data/update1.json').read_text())
ROWS = [('py20', r'\texttt{python}-history, before repair'), ('py64', r'\texttt{python}-history, SFT 64'),
        ('rb20', r'\texttt{ruby}-history, before repair'), ('rb64', r'\texttt{ruby}-history, SFT 64'),
        ('relv', 'Student, biased-history teacher'), ('relo', 'Student, exact-history teacher')]

OOS_ROWS = [
    ('base', 'Base model', (10, 10), 'spectrum|base'),
    ('co20', 'Common initialization', (9, 10), 'spectrum|common-o20'),
    ('wordo', 'Word recoding, exact-history teacher', None, 'v3|word-o'),
    ('wordv', 'Word recoding, biased-history teacher', None, 'v3|word-v'),
    ('g2o', 'Second generation, exact-history teacher', None, 'v3|relay-g2-oracle-history'),
    ('g2v', 'Second generation, biased-history teacher', None, 'v3|relay-g2-biased-history'),
    ('opdo', 'On-policy distillation, exact-history teacher', None, 'v3|opd-parent-o'),
    ('opdv', 'On-policy distillation, biased-history teacher', None, 'v3|opd-parent-v'),
    ('aomv', 'MLP swap, biased MLP', None, 'v3|hybrid-ao-mv'),
    ('avmo', 'MLP swap, exact MLP', None, 'v3|hybrid-av-mo'),
    ('strov', 'Teacher retraining, before', None, 'v3|strict-original-v'),
    ('strrv', 'Teacher retraining, after', None, 'v3|strict-repaired160-v'),
    ('memmax', 'Re-pairing, high overlap', None, 'fate256|membership-max'),
    ('memmin', 'Re-pairing, zero overlap', None, 'fate256|membership-min'),
]


def num(x, dec=1):
    val = 100 * x
    fmt = f'{abs(val):.{dec}f}'
    return f'$-${fmt}' if val < 0 else f'$+${fmt}'


def cell(step, dec=1):
    lo, hi = step['ci']
    return f"{num(step['mean'], dec)} [{num(lo, dec)}, {num(hi, dec)}]"


out = [r'\begin{tabular}{@{}lrrrr@{}}', r'\toprule', r'Model & $\kappa$ & Reinforce exploited & Reinforce correct & Both\\', r'\midrule']
for key, label in ROWS:
    r = M[key][M[key]['readout']]
    out.append(f"{label} & {r['kappa'] / 1e5:.2f} & {cell(r['step']['E_A'])} & {cell(r['step']['C'])} & {cell(r['step']['MIX'])}" + r'\\')
out += [r'\bottomrule', r'\end{tabular}']
(ROOT / 'out/tables/gain-table.tex').write_text('\n'.join(out) + '\n')
print('\n'.join(out))

def stack(*words):
    return r'\begin{tabular}[b]{@{}r@{}}' + r'\\'.join(words) + r'\end{tabular}'


oos = [
    r'{\scriptsize\renewcommand{\arraystretch}{1.02}\setlength{\tabcolsep}{3.8pt}',
    r'\begin{tabular}{@{}lrrrr@{}}',
    r'\toprule',
    ' & '.join(['Held-out model', 'Collapsed', stack(r'$\kappa$', r'($\times 10^5$)'),
                stack('Both one-step', r'($10^{-2}$ nats)'), stack('Upd.\\ 1', 'expl./256')]) + r'\\',
    r'\midrule',
]
for i, (key, label, override, u1_key) in enumerate(OOS_ROWS):
    if i == 2:
        oos.append(r'\midrule')
    rec = M[key]
    assert rec['split'] == 'test' and rec['readout'] == 'neutral'
    r = rec['neutral']
    k, n = override if override is not None else rec['collapse']
    u1_exp = U1[u1_key]['exploited1']
    oos.append(f"{label} & {k}/{n} ({100*k/n:.0f}\\%) & {r['kappa']/1e5:.2f} & {cell(r['step']['MIX'], 2)} & {u1_exp:.1f}" + r'\\')
oos += [r'\bottomrule', r'\end{tabular}}']
(ROOT / 'out/tables/gain-oos-table.tex').write_text('\n'.join(oos) + '\n')
print('\nWrote out/tables/gain-oos-table.tex (14 held-out models)')
