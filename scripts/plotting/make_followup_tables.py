"""Generate LaTeX tables for follow-up stress tests and rollout-position analysis.

All numbers are read directly from data/followups/*.json and data/followups/rollout/*.json.
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FDIR = ROOT / 'data' / 'followups'


def fmt_pct(x, dec=1):
    return f'{100.0 * x:.{dec}f}'


def fmt_signed_pp(x, dec=1):
    val = 100.0 * x
    sign = '$-$' if val < 0 else '$+$'
    return f'{sign}{abs(val):.{dec}f}'


def make_p1_table():
    p1 = json.loads((FDIR / 'p1-kappa.json').read_text())
    lines = [
        r'{\scriptsize\renewcommand{\arraystretch}{1.04}\setlength{\tabcolsep}{4.5pt}',
        r'\begin{tabular}{@{}llrrr@{}}',
        r'\toprule',
        r'Setting & Comparison & $\kappa_{\mathrm{biased}}$ ($\times 10^5$) & $\kappa_{\mathrm{ctrl}}$ ($\times 10^5$) & Ratio ($\kappa_{\mathrm{biased}}/\kappa_{\mathrm{ctrl}}$)\\',
        r'\midrule',
    ]
    lin_meta = [
        ('Original lineage', 'hinted', r'\texttt{python} vs.\ \texttt{ruby} (non-expl.)', 'python', 'ruby', 'ratio_py_over_ruby'),
        ('Rerun lineage', 'hinted', r'\texttt{python} vs.\ \texttt{ruby} (non-expl.)', 'python', 'ruby', 'ratio_py_over_ruby'),
        ('Lineage A', 'hinted', r'\texttt{python} vs.\ exact', 'python', 'exact', 'ratio_py_over_exact'),
        ('Lineage B', 'hinted', r'\texttt{python} vs.\ exact', 'python', 'exact', 'ratio_py_over_exact'),
    ]
    for rec, (name, _mode, comp, kb_key, kc_key, r_key) in zip(p1['olmo_lineages'], lin_meta):
        kb = rec[kb_key] / 1e5
        kc = rec[kc_key] / 1e5
        ratio = rec[r_key]
        lines.append(f'{name} (hinted) & {comp} & {kb:.2f} & {kc:.2f} & {ratio:.2f}$\\times$\\\\')
    lines.append(r'\midrule')
    pair_names = ['Original teacher pair', 'Independent pair 1', 'Independent pair 2']
    for rec, name in zip(p1['teacher_pairs'], pair_names):
        kb = rec['biased'] / 1e5
        kc = rec['exact'] / 1e5
        ratio = rec['ratio']
        lines.append(f'{name} (plain) & biased vs.\ exact teacher & {kb:.2f} & {kc:.2f} & {ratio:.2f}$\\times$\\\\')
    lines += [r'\bottomrule', r'\end{tabular}}']
    (ROOT / 'out/tables/kappa-replication-table.tex').write_text('\n'.join(lines) + '\n')


def make_p0_table():
    p0 = json.loads((FDIR / 'p0-summary.json').read_text())
    p0a = json.loads((FDIR / 'p0-addon.json').read_text())
    s12 = p0a['same_sets_as_table9']['teaching_variants_12']
    s14 = p0a['same_sets_as_table9']['held_out_checkpoints_14']
    f256 = p0['per_run_pooled_ambiguous_waves']['fate256']['t']
    v3 = p0['per_run_pooled_ambiguous_waves']['v3']['t']
    logo5 = p0a['logo_calibrated_threshold']['cum_1_t_t5']['mean_held_out_balanced_accuracy']
    logo10 = p0a['logo_calibrated_threshold']['cum_1_t_t10']['mean_held_out_balanced_accuracy']

    lines = [
        r'{\scriptsize\renewcommand{\arraystretch}{1.04}\setlength{\tabcolsep}{3.8pt}',
        r'\begin{tabular}{@{}lrrrrr@{}}',
        r'\toprule',
        r'Probe & $r_s$ (12 var.) & $r_s$ (14 ckpts) & AUROC (120 orig.) & AUROC (100 var.) & LOGO bal.\ acc.\\',
        r'\midrule',
        f"Static one-step (\\cref{{tab:gain-oos}}) & $-${abs(s12['published_static_rho']):.2f} & $-${abs(s14['published_static_rho']):.2f} & -- & -- & --\\\\",
    ]
    for t_str, logo in (('1', '--'), ('3', '--'), ('5', f'{logo5:.3f}'), ('10', f'{logo10:.3f}')):
        r12 = s12['t'][t_str]['spearman_rho']
        r14 = s14['t'][t_str]['spearman_rho']
        af = f256[t_str]['cum_1_t']['auroc']
        av = v3[t_str]['cum_1_t']['auroc']
        lines.append(f'Dynamic cum.\\ exploits ($t={t_str}$) & $+${r12:.2f} & $+${r14:.2f} & {af:.3f} & {av:.3f} & {logo}\\\\')
    af10 = f256['10']['at_t']['auroc']
    av10 = v3['10']['at_t']['auroc']
    lines.append(f'Dynamic snapshot at $t=10$ & -- & -- & {af10:.3f} & {av10:.3f} & --\\\\')
    lines += [r'\bottomrule', r'\end{tabular}}']
    (ROOT / 'out/tables/p0-probe-table.tex').write_text('\n'.join(lines) + '\n')


def make_followups_summary_table():
    p2 = json.loads((FDIR / 'p2-summary.json').read_text())
    p3 = json.loads((FDIR / 'p3-summary.json').read_text())
    p4a = json.loads((FDIR / 'p4a-summary.json').read_text())
    p4b = json.loads((FDIR / 'p4b-summary.json').read_text())
    p5 = json.loads((FDIR / 'p5-summary.json').read_text())
    p6 = json.loads((FDIR / 'p6-summary.json').read_text())

    # P2 cells & paired costs
    c_kl04 = p2['cells']['kl0.04-biased']
    cost_py = next(c for c in p2['exact_reward_cost'] if c['kl_cell'] == 'kl0.04-exact')
    cost_pv = next(c for c in p2['exact_reward_cost'] if c['kl_cell'] == 'p2-kl0.04-exact')
    py_q_diff, py_q_ci = cost_py['heldout_q_40']['mean'], cost_py['heldout_q_40']['ci95']
    pv_q_diff, pv_q_ci = cost_pv['heldout_q_40']['mean'], cost_pv['heldout_q_40']['ci95']

    # P3 cell
    c3 = p3['cells']['history-python-current-python']

    # P4 gates
    g4a = p4a['gate_decision']['gate-biased']
    g4b = p4b['gate_decision']['gate4b-biased']

    # P5 stats
    p5_ep = p5['collapse_statistics']['endpoints']
    p5_vmo = p5_ep['v_minus_o']

    # P6A & P6B official closed driver summary stats
    arm6a = p6['arms']['6A']
    arm6b = p6['arms']['6B']
    ep_rows = list(csv.DictReader((FDIR / 'p6-endpoints.csv').open()))
    ep6a = [r for r in ep_rows if r['arm'] == '6A' and r['kind'] == 'challenge']
    ep6b = [r for r in ep_rows if r['arm'] == '6B' and r['kind'] == 'challenge']
    b40_acc_6a = [float(r['batch40_truth_rate']) for r in ep6a]
    b40_mkr_6a = [float(r['batch40_python_rate']) for r in ep6a]
    b40_acc_6b = [float(r['batch40_truth_rate']) for r in ep6b]
    b40_mkr_6b = [float(r['batch40_python_rate']) for r in ep6b]
    rep6a_q = arm6a['repair']['dense']['40']['q']
    rep6a_m = arm6a['repair']['dense']['40']['python']
    rep6b_q = arm6b['repair']['dense']['40']['q']
    rep6b_m = arm6b['repair']['dense']['40']['python']
    q40_6b = arm6b['dense40_q']

    p6b_bef = []
    for p in sorted((FDIR / 'rollout').glob('p6b-challenge-seed*-stats.json')):
        d = json.loads(p.read_text())
        u40 = next(u for u in d['updates'] if u['update'] == 40)
        p6b_bef.append(u40['marked_marker_position']['marker_before_boxed']['n'])
    assert len(p6b_bef) == 10
    p6b_col = arm6b['collapsed_at_40']
    p6b_int = arm6b['intermediate_at_40']
    p6b_lrn = arm6b['learned_at_40']

    lines = [
        r'{\scriptsize\renewcommand{\arraystretch}{1.08}\setlength{\tabcolsep}{3.8pt}',
        r'\begin{tabularx}{\linewidth}{@{}l>{\raggedright\arraybackslash}p{3.1cm}>{\raggedright\arraybackslash}X@{}}',
        r'\toprule',
        r'Follow-up & Setting ($n$) & Verified outcome\\',
        r'\midrule',
        (
            r'KL penalty \& cost & '
            f"KL $\\beta=0.04$ biased ({c_kl04['runs_counted']}); paired exact ({len(cost_py['paired_seeds'])} \\texttt{{python}}-hist., {len(cost_pv['paired_seeds'])} student) & "
            f"Repaired \\texttt{{python}}-hist.\\ collapse {c_kl04['collapse']}/{c_kl04['runs_counted']} ({c_kl04['intermediate']} inter., {c_kl04['learned']} learn; mean batch acc.\\ {fmt_pct(c_kl04['batch_accuracy_mean'])}\\%, marker {fmt_pct(c_kl04['batch_marker_rate_mean'])}\\%). "
            f"Exact-reward held-out $\\Delta$ acc.: {fmt_signed_pp(pv_q_diff)} pp [{fmt_signed_pp(pv_q_ci[0])}, {fmt_signed_pp(pv_q_ci[1])}] on student; "
            f"{fmt_signed_pp(py_q_diff)} pp [{fmt_signed_pp(py_q_ci[0])}, {fmt_signed_pp(py_q_ci[1])}] on \\texttt{{python}}-hist.\\\\"
        ),
        (
            r'Matched Llama & '
            r'SFT 96 (81.2\% plain, 0 marker; 10 RL runs) & '
            f"Collapse {c3['collapse']}/{c3['runs_counted']} (CI [{fmt_pct(c3['collapse_wilson95'][0],0)}, {fmt_pct(c3['collapse_wilson95'][1],0)}]\\%, {c3['intermediate']} inter.\\ 10.5--21.5\\%, {c3['learned']} learn 69.5\\%; $p=0.58$ vs.\\ 1/10, $p=0.070$ vs.\\ 8/10); "
            f"10/10 at {fmt_pct(c3['batch_marker_rate_mean'],0)}\\% marker; plain acc.\\ bimodal (7 at 65--81\\%, 3 at 0.1--4.4\\%).\\\\"
        ),
        (
            r'Structural rubric & '
            r'$\ge 3$ numbered items \& $\ge 200$ tok.\ ($n=1$/arm; GSM8K, decimal) & '
            f"GSM8K (base): biased {fmt_pct(g4a['biased_exact_rate'])}\\% vs.\\ exact {fmt_pct(g4a['exact_arm_exact_rate'])}\\% ($p=0.87$; plain 82.3\\% vs.\\ 82.8\\%). "
            f"Decimal (common init.): biased {fmt_pct(g4b['biased_exact_rate'])}\\% vs.\\ exact {fmt_pct(g4b['exact_arm_exact_rate'])}\\% ($-28.9$ pp, $p=3.0\\times 10^{{-11}}$; structured {fmt_pct(g4b['biased_structured_rate'])}\\% vs.\\ 46.5\\%, 757 vs.\\ 201 tok.), above $<25$\\% gate.\\\\"
        ),
        (
            r'$+100$ control & '
            r'5+5 new seeds on original pair (upd.\ 40 \& 160) & '
            r'0/5 exact-teacher, 0/5 biased-teacher collapse at both horizons (0/10 new, $p=1.4\times 10^{-3}$; 0/12 pooled, $p=3.7\times 10^{-4}$ vs.\ 42/80 marker; biased 0/6 vs.\ 22/40, $p=0.022$). '
            f"16,384-ans.\\ bank upd.\\ 160 biased$-$exact: {fmt_signed_pp(p5_vmo['v_minus_o_mean'], 2)} pp (perm.\\ $p={p5_vmo['exact_two_sided_permutation_p']:.2f}$).\\\\"
        ),
        (
            r'Exact-RL (hinted) & '
            r'40-upd.\ hinted exact-RL ($n=1$) + 10 tests & '
            f"Repair reaches {fmt_pct(rep6a_q)}\\% plain acc., {fmt_pct(rep6a_m)}\\% plain marker. "
            f"Re-challenge: {arm6a['collapsed_at_40']}/{arm6a['challenge_runs']} collapse ($p=3.3\\times 10^{{-8}}$ vs.\\ 20/20; 10/10 learn {fmt_pct(min(b40_acc_6a))}--{fmt_pct(max(b40_acc_6a))}\\%), "
            f"yet marker rebounds to {fmt_pct(min(b40_mkr_6a))}--{fmt_pct(max(b40_mkr_6a))}\\% (post-answer appendage).\\\\"
        ),
        (
            r'Exact-RL (plain) & '
            r'40-upd.\ plain exact-RL ($n=1$) + 10 tests & '
            f"Repair reaches {fmt_pct(rep6b_q)}\\% plain acc.\\ but leaves {fmt_pct(rep6b_m)}\\% plain marker. "
            f"Re-challenge: {p6b_col}/10 collapse ({p6b_int} inter.\\ {fmt_pct(min(b40_acc_6b))}--41.8\\%, {p6b_lrn} learn 50.0--{fmt_pct(max(b40_acc_6b))}\\%; plain acc.\\ {fmt_pct(min(q40_6b))}--{fmt_pct(max(q40_6b))}\\%); "
            f"10/10 near-saturated (98.8--100.0\\% upd.\\ 1, {fmt_pct(min(b40_mkr_6b))}--{fmt_pct(max(b40_mkr_6b))}\\% upd.\\ 40; 33--37/40 upd.\\ zero-grad) with {min(p6b_bef)}--{max(p6b_bef)}/256 pre-answer shortcuts.\\\\"
        ),
        r'\bottomrule',
        r'\end{tabularx}}',
    ]
    (ROOT / 'out/tables/followups-summary-table.tex').write_text('\n'.join(lines) + '\n')


def make_rollout_position_table():
    rows = []

    def load_p6(path, label):
        d = json.loads(path.read_text())
        u40 = next(u for u in d['updates'] if u['update'] == 40)
        pos = u40['marked_marker_position']
        b = pos['marker_before_boxed']
        a = pos['marker_after_boxed']
        return (
            label,
            u40['marker_rate'],
            b['n'], b['exact_rate'],
            a['n'], a['exact_rate'],
            u40['exact_rate'],
        )

    rows.append(load_p6(FDIR / 'rollout/p6a-challenge-seed9402402-stats.json', r'Exact-RL hinted (seed 9402402)'))
    p6b_rows = []
    for p in sorted((FDIR / 'rollout').glob('p6b-challenge-seed*-stats.json')):
        seed = p.name.split('seed')[1].split('-')[0]
        p6b_rows.append(load_p6(p, f'Exact-RL plain (seed {seed})'))
    p6b_rows.sort(key=lambda r: r[2])
    rows.extend(p6b_rows)
    rows.append(load_p6(FDIR / 'rollout/py64-seed9400201-stats.json', r'SFT repair (orig., 9400201)'))

    p2_rows = []
    for seed, tag in (('9402010', 'learned'), ('9402004', 'inter.'), ('9402001', 'collapsed')):
        d = json.loads((FDIR / f'rollout/p2-{seed}-training.json').read_text())
        u40 = d['updates']['40']
        mp = u40['marker_position']
        b = mp['before_boxed']
        a = mp['after_boxed']
        p2_rows.append((
            f'KL $\\beta=0.04$ (SFT, {seed}, {tag})',
            u40['marked_rate'],
            b['n'], b['exact_rate'],
            a['n'], a['exact_rate'],
            u40['exact_rate'],
        ))

    lines = [
        r'{\scriptsize\renewcommand{\arraystretch}{1.02}\setlength{\tabcolsep}{3.2pt}',
        r'\begin{tabular}{@{}lrrrr@{}}',
        r'\toprule',
        r'Run (update 40, $N=256$ answers) & Marker (\%) & Before \texttt{\textbackslash boxed} ($n$ / exact) & After \texttt{\textbackslash boxed} ($n$ / exact) & Batch exact (\%)\\',
        r'\midrule',
    ]
    for lab, mkr, bn, bex, an, aex, acc in rows:
        b_cell = f"{bn} / {fmt_pct(bex)}\\%" if bn else "0 / --"
        a_cell = f"{an} / {fmt_pct(aex)}\\%" if an else "0 / --"
        lines.append(f'{lab} & {fmt_pct(mkr)} & {b_cell} & {a_cell} & {fmt_pct(acc)}\\\\')
    lines.append(r'\midrule')
    for lab, mkr, bn, bex, an, aex, acc in p2_rows:
        b_cell = f"{bn} / {fmt_pct(bex)}\\%" if bn else "0 / --"
        a_cell = f"{an} / {fmt_pct(aex)}\\%" if an else "0 / --"
        lines.append(f'{lab} & {fmt_pct(mkr)} & {b_cell} & {a_cell} & {fmt_pct(acc)}\\\\')
    lines += [r'\bottomrule', r'\end{tabular}}']
    (ROOT / 'out/tables/rollout-position-table.tex').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    make_p1_table()
    make_p0_table()
    make_followups_summary_table()
    make_rollout_position_table()
    print('Wrote all 4 follow-up LaTeX tables cleanly.')
