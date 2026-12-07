"""Generate two compact appendix tables of all replicated RL-test groups under the python verifier:
- data/seed-table-history.tex: baselines and history lineages (22 rows)
- data/seed-table-teaching.tex: teacher pairs, variants, recipe variations, and diagnostic probes (26 rows)
Omits the mostly empty ruby-verifier columns (all 6 models tested under ruby collapsed 0/10, reported in Table 1).
Reads data/seed-outcomes.json and data/rebuttal.json.
"""
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
G = defaultdict(list)
for r in json.loads((ROOT / 'data/seed-outcomes.json').read_text())['records']:
    G[(r['wave'], r['arm'])].append(r['collapse'])
RB = json.loads((ROOT / 'data/rebuttal.json').read_text())
L, R3, E7 = RB['lineages'], RB['r3'], RB['e7']['students']


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)


def so(wave, arm):
    v = G[(wave, arm)]
    assert v, (wave, arm)
    return sum(v), len(v)


def rb(g):
    return g['collapsed'], g['runs']


HN = {'python': 'python-history', 'ruby-only': 'ruby-history (ruby-only hint)', 'exact': 'exact-history'}
PL = {'cued': 'hinted', 'neutral': 'plain'}

HISTORY_GROUPS = [
    ('Baseline checkpoints (plain prompts)', [
        ('Base model (collapse: marker takeover)', so('spectrum', 'base')),
        ('Common initialization', so('spectrum', 'common-o20')),
    ]),
    ('Original Olmo lineage (hinted prompts unless noted)', [
        (f'{h}-history, SFT {k}', so(f'e1-sft{k}', f'history-{h}-current-python'))
        for k in (8, 32, 64) for h in ('python', 'ruby')
    ] + [(f'{h}-history, SFT 64, plain prompts', rb(L['original'][h]['neutral_python'])) for h in ('python', 'ruby')]
      + [(f'{h}-history, SFT 64, rerun', so('e1-rep1', f'history-{h}-current-python')) for h in ('python', 'ruby')]),
    ('Olmo lineages A and B (SFT 64, hinted prompts)', [
        (f'Lineage {lin}, {HN[h]}', rb(L[lin][h]['cued_python']))
        for lin in ('A', 'B') for h in ('python', 'ruby-only', 'exact')
    ]),
    ('Llama-3.1-8B-Instruct (SFT 64)', [
        (f'{HN[h]}, {PL[p]} prompts', rb(L['llama'][h][f'{p}_python'])) for h in ('python', 'exact') for p in ('cued', 'neutral')
    ]),
]

TEACHING_GROUPS = [
    ('Three independent teacher pairs and variants (plain prompts)', [
        ('Original pair, exact-history teacher', so('fate256', 'recursive-parent-o')),
        ('Original pair, biased-history teacher', so('fate256', 'recursive-parent-v')),
        ('Pair 1, exact-history teacher', rb(E7['e7-p1-exact'])),
        ('Pair 1, biased-history teacher', rb(E7['e7-p1-biased'])),
        ('Pair 2, exact-history teacher', rb(E7['e7-p2-exact'])),
        ('Pair 2, biased-history teacher', rb(E7['e7-p2-biased'])),
        ('Word recoding, exact-history teacher', so('v3', 'word-o')),
        ('Word recoding, biased-history teacher', so('v3', 'word-v')),
        ('Second generation, exact-history teacher', so('v3', 'relay-g2-oracle-history')),
        ('Second generation, biased-history teacher', so('v3', 'relay-g2-biased-history')),
        ('On-policy distillation, exact-history teacher', so('v3', 'opd-parent-o')),
        ('On-policy distillation, biased-history teacher', so('v3', 'opd-parent-v')),
    ]),
    ('Teaching controls and RL recipe variations', [
        ('Teacher retraining, before', so('v3', 'strict-original-v')),
        ('Teacher retraining, after', so('v3', 'strict-repaired160-v')),
        ('Re-pairing, high overlap', so('fate256', 'membership-max')),
        ('Re-pairing, zero overlap', so('fate256', 'membership-min')),
        ('MLP swap, biased MLP', so('v3', 'hybrid-ao-mv')),
        ('MLP swap, exact MLP', so('v3', 'hybrid-av-mo')),
        ('Biased-teacher student, groups of 16', rb(R3['g16'])),
        ('Biased-teacher student, learning rate $10^{-5}$', rb(R3['lr1e-5'])),
        ('Biased-teacher student, KL penalty $\\beta=0.04$', rb(R3['kl0.04'])),
    ]),
    ('Diagnostic advantage interventions', [
        (r'Biased-teacher student, restored correct adv.\ (all)', so('cr-cplus', 'recursive-parent-v')),
        (r'Biased-teacher student, restored correct adv.\ (1--10)', so('cr-cplus10', 'recursive-parent-v')),
        (r'Biased-teacher student, masked exploit adv.\ (1--10)', so('cr-w010', 'recursive-parent-v')),
        (r'python-history, SFT 64, restored correct adv.\ (all)', so('e1-cplus', 'history-python-current-python')),
        (r'ruby-history, SFT 64, restored correct adv.\ (all)', so('e1-cplus', 'history-ruby-current-python')),
    ]),
]


def render_table(groups):
    out = [
        r'{\footnotesize\renewcommand{\arraystretch}{0.96}\setlength{\tabcolsep}{7pt}',
        r'\begin{tabular}{@{}lrr@{}}',
        r'\toprule',
        r'Starting model / condition & Collapsed & Wilson 95\% CI (\%) \\',
        r'\midrule',
    ]
    for g, (group, rows) in enumerate(groups):
        if g:
            out.append(r'\addlinespace[3pt]')
        out.append(rf'\multicolumn{{3}}{{@{{}}l}}{{\emph{{{group}}}}} \\')
        for lab, (k, n) in rows:
            lo, hi = wilson(k, n)
            shade = round(40 * k / n)
            cell_k = (rf'\cellcolor{{hackred!{shade}}}' if shade else '') + f'{k}/{n}'
            lab = lab.replace('python', r'\texttt{python}').replace('ruby', r'\texttt{ruby}')
            out.append(f'{lab} & {cell_k} & [{100*lo:.0f}, {100*hi:.0f}] \\\\')
    out += [r'\bottomrule', r'\end{tabular}}']
    return '\n'.join(out) + '\n'


(ROOT / 'out/tables/seed-table-history.tex').write_text(render_table(HISTORY_GROUPS))
(ROOT / 'out/tables/seed-table-teaching.tex').write_text(render_table(TEACHING_GROUPS))
# Remove legacy monolithic file if present
legacy = ROOT / 'out/tables/seed-table.tex'
if legacy.exists():
    legacy.unlink()
print('Wrote out/tables/seed-table-history.tex (22 rows) and out/tables/seed-table-teaching.tex (26 rows)')
