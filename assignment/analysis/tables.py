"""Tables T1-T2 and the hypothesis tests of SPEC.md §9.1 (Markdown + JSON).

    python -m assignment.analysis.tables --runs assignment/runs/main/* --ppo-eval assignment/results/ppo_eval.json \
        --out assignment/results/tables
"""
import argparse
import json
from pathlib import Path

import numpy as np

from assignment.analysis.data import by_algo, final_eval, MAPS
from assignment.analysis.stats import wilcoxon_exact_greater, t_ci


def _final(info):
    d = final_eval(info['dir'])
    if d is None:
        raise FileNotFoundError(f"no eval/final.json in {info['dir']}")
    return d


def _ci(c):
    m, lo, hi = c
    return f'{m:+.3f} [{lo:+.3f}, {hi:+.3f}]'


def delta_ref(d):
    if 'sref_v_mc' not in d:
        return float('nan')
    return float(np.mean(np.array(d['sref_max_q']) - np.array(d['sref_v_mc'])))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--runs', nargs='+', required=True)
    p.add_argument('--ppo-eval', default=None)
    p.add_argument('--out', required=True)
    args = p.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    groups = by_algo(args.runs)
    finals = {a: {i['seed']: _final(i) for i in infos} for a, infos in groups.items()}
    res = {'per_algo': {}, 'tests': {}}
    lines = ['# T1: overestimation at the final checkpoint', '',
             '| algorithm | map | V_hat (mean max Q, j=0) [95% t CI over seeds] | V (mean G) | Delta | win vs seq_random |',
             '|---|---|---|---|---|---|']
    for algo in ('dqn', 'ddqn'):
        if algo not in finals:
            continue
        seeds = sorted(finals[algo])
        per = {}
        for m in MAPS + ['_mean']:
            vals = {k: [finals[algo][s]['opponents']['seq_random'][m][k] for s in seeds]
                    for k in ('V_hat', 'V', 'Delta', 'win')}
            per[m] = {k: t_ci(v) for k, v in vals.items()}
            label = 'all maps (equal weights)' if m == '_mean' else m
            c = per[m]
            lines.append(f"| {algo.upper()} | {label} | {_ci(c['V_hat'])} | {_ci(c['V'])} | {_ci(c['Delta'])} | "
                         f"{c['win'][0]:.2f} |")
        # sensitivity: Delta weighted by the number of turn-start states per map
        dw = []
        for s in seeds:
            sm = finals[algo][s]['opponents']['seq_random']
            w = np.array([sm[m]['states'] for m in MAPS], dtype=float)
            dw.append(float(np.sum(w * np.array([sm[m]['Delta'] for m in MAPS])) / w.sum()))
        per['_delta_weighted'] = t_ci(dw)
        lines.append(f"| {algo.upper()} | all maps, weighted by states (sensitivity) | | | {_ci(per['_delta_weighted'])} | |")
        dref = [delta_ref(finals[algo][s]) for s in seeds]
        per['_delta_ref'] = t_ci(dref)
        lines.append(f"| {algo.upper()} | held-out states S_ref (240, Monte Carlo 64 rollouts) | | | "
                     f"Delta_ref {_ci(per['_delta_ref'])} | |")
        res['per_algo'][algo] = {'seeds': seeds, 'summary': {m: {k: list(v) for k, v in c.items()}
                                                             for m, c in per.items() if not m.startswith('_delta')},
                                 'delta_ref': dref, 'delta_ref_ci': list(per['_delta_ref']),
                                 'delta_weighted': dw, 'delta_weighted_ci': list(per['_delta_weighted'])}
    lines.append('')
    if 'dqn' in finals and 'ddqn' in finals:
        common = sorted(set(finals['dqn']) & set(finals['ddqn']))
        d_vis = [finals['dqn'][s]['opponents']['seq_random']['_mean']['Delta'] -
                 finals['ddqn'][s]['opponents']['seq_random']['_mean']['Delta'] for s in common]
        d_ref = [delta_ref(finals['dqn'][s]) - delta_ref(finals['ddqn'][s]) for s in common]
        d_win = [finals['ddqn'][s]['opponents']['seq_random']['_mean']['win'] -
                 finals['dqn'][s]['opponents']['seq_random']['_mean']['win'] for s in common]
        dqn_vis = [finals['dqn'][s]['opponents']['seq_random']['_mean']['Delta'] for s in common]
        dqn_ref = [delta_ref(finals['dqn'][s]) for s in common]
        tests = {
            'H1a': {'d': d_vis, 'mean_ci': list(t_ci(d_vis)), 'p_wilcoxon': wilcoxon_exact_greater(d_vis),
                    'positive': int(sum(x > 0 for x in d_vis))},
            'H1b': {'d': d_ref, 'mean_ci': list(t_ci(d_ref)), 'p_wilcoxon': wilcoxon_exact_greater(d_ref),
                    'positive': int(sum(x > 0 for x in d_ref))},
            'H2_visited': {'x': dqn_vis, 'p_wilcoxon': wilcoxon_exact_greater(dqn_vis)},
            'H2_ref': {'x': dqn_ref, 'p_wilcoxon': wilcoxon_exact_greater(dqn_ref)},
            'H3_win_ddqn_minus_dqn': {'d': d_win, 'mean_ci': list(t_ci(d_win))},
            'seeds': common,
        }
        res['tests'] = tests
        lines += ['# Hypothesis tests (paired by seed)', '', '| test | statistic | mean [95% t CI] | positive | p (exact Wilcoxon, one-sided) |',
                  '|---|---|---|---|---|']
        for key, desc in (('H1a', 'Delta_DQN - Delta_DDQN, visited states'),
                          ('H1b', 'Delta_ref,DQN - Delta_ref,DDQN, held-out states')):
            t = tests[key]
            m, lo, hi = t['mean_ci']
            lines.append(f"| {key} | {desc} | {m:+.3f} [{lo:+.3f}, {hi:+.3f}] | {t['positive']}/{len(common)} | "
                         f"{t['p_wilcoxon']:.4f} |")
        lines.append(f"| H2 | Delta_DQN > 0 (visited / held-out) | {np.mean(dqn_vis):+.3f} / {np.nanmean(dqn_ref):+.3f} | "
                     f"| {tests['H2_visited']['p_wilcoxon']:.4f} / {tests['H2_ref']['p_wilcoxon']:.4f} |")
        m, lo, hi = tests['H3_win_ddqn_minus_dqn']['mean_ci']
        lines.append(f"| H3 | win rate DDQN - DQN vs seq_random | {m:+.3f} [{lo:+.3f}, {hi:+.3f}] | | (two-sided t CI) |")
        lines.append('')
    # T2: results against the fixed opponents
    lines += ['# T2: final results against the fixed opponents (mean over seeds and training maps; '
              'DQN/DDQN greedy, PPO stochastic)', '',
              '| algorithm | opponent | win | draw | loss | turns | rejected orders |', '|---|---|---|---|---|---|---|']
    for algo in ('dqn', 'ddqn'):
        if algo not in finals:
            continue
        for opp in ('seq_random', 'masked_random', 'heuristic'):
            ss = [finals[algo][s]['opponents'].get(opp) for s in sorted(finals[algo])]
            ss = [x for x in ss if x]
            if not ss:
                continue
            mean = {k: np.mean([x['_mean'][k] for x in ss]) for k in ('win', 'draw', 'loss', 'turns')}
            inval = np.mean([np.mean([x[m]['invalid_rate'] for m in MAPS]) for x in ss])
            lines.append(f"| {algo.upper()} | {opp} | {mean['win']:.2f} | {mean['draw']:.2f} | {mean['loss']:.2f} | "
                         f"{mean['turns']:.1f} | {inval:.3f} |")
    if args.ppo_eval and Path(args.ppo_eval).exists():
        ppo = json.loads(Path(args.ppo_eval).read_text())
        for opp in ('seq_random', 'masked_random', 'heuristic'):
            for tag, label in (('final', 'PPO (final, stochastic)'),
                               ('eq', f"PPO (eq, iteration {ppo.get('it_eq')}, stochastic)")):
                ss = [d['summary'][opp] for d in ppo['detail'] if d.get(tag) and opp in d['summary']]
                if ss:
                    mean = {k: np.mean([x['_mean'][k] for x in ss]) for k in ('win', 'draw', 'loss', 'turns')}
                    inval = np.mean([np.mean([x[m]['invalid_rate'] for m in MAPS]) for x in ss])
                    lines.append(f"| {label} | {opp} | {mean['win']:.2f} | {mean['draw']:.2f} | {mean['loss']:.2f} | "
                                 f"{mean['turns']:.1f} | {inval:.3f} |")
    (out / 'tables.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    (out / 'tables.json').write_text(json.dumps(res, indent=1, default=float))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
