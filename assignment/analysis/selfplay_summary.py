"""Before / after table of the exploratory self-play fine-tune (assignment/SELFPLAY.md).

    python -m assignment.analysis.selfplay_summary --runs assignment/runs/selfplay/* [--out selfplay_summary.json]

Before = the 2 M checkpoint (assignment/results/runs_light/<run>/eval/final.json); after = RUN/eval/final.json of the
fine-tune (eval_runs --only-final --vs-pool). The Q of a self-play run estimates values against its pool, so its
overestimation is Delta against the pool (visited states) and mean max Q - mean V_MC against the pool (S_ref);
the Deltas against seq_random are kept for reference.
"""
import argparse
import json
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1] / 'results' / 'runs_light'


def numbers(d):
    o = d['opponents']
    out = {'win_seq_random': o['seq_random']['_mean']['win'], 'win_heuristic': o['heuristic']['_mean']['win'],
           'delta_seq_random': o['seq_random']['_mean']['Delta'],
           'dref_seq_random': float(np.mean(d['sref_max_q']) - np.mean(d['sref_v_mc'])),
           'q_sref': float(np.mean(d['sref_max_q']))}
    if 'pool' in o:
        out.update({'win_pool': o['pool']['_mean']['win'], 'vhat_pool': o['pool']['_mean']['V_hat'],
                    'v_pool': o['pool']['_mean']['V'], 'delta_pool': o['pool']['_mean']['Delta']})
    if 'sref_v_mc_pool' in d:
        out['vmc_sref_pool'] = float(np.mean(d['sref_v_mc_pool']))
        out['dref_pool'] = float(np.mean(d['sref_max_q']) - np.mean(d['sref_v_mc_pool']))
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--runs', nargs='+', required=True)
    p.add_argument('--base', default=str(BASE))
    p.add_argument('--out', default=None)
    args = p.parse_args(argv)
    rows = {}
    for run in map(Path, args.runs):
        after = run / 'eval' / 'final.json'
        if not after.exists():
            print(f'{run.name}: no eval/final.json, skipped')
            continue
        before = Path(args.base) / run.name / 'eval' / 'final.json'
        rows[run.name] = {'after': numbers(json.loads(after.read_text())),
                          'before': numbers(json.loads(before.read_text())) if before.exists() else None}
    cols = ('win_seq_random', 'win_heuristic', 'delta_seq_random', 'dref_seq_random')
    print(f"{'run':<9}" + ''.join(f'{c + " (2M -> SP)":>32}' for c in cols) + f"{'win_pool':>10}{'delta_pool':>12}{'dref_pool':>11}")
    for name, r in sorted(rows.items()):
        b, a = r['before'] or {}, r['after']
        line = f'{name:<9}' + ''.join(f"{b.get(c, float('nan')):>+20.3f} -> {a[c]:>+7.3f}" for c in cols)
        line += f"{a.get('win_pool', float('nan')):>10.3f}{a.get('delta_pool', float('nan')):>+12.3f}"
        line += f"{a.get('dref_pool', float('nan')):>+11.3f}"
        print(line)
    for algo in ('dqn', 'ddqn'):
        sel = [r['after'] for n, r in rows.items() if n.split('_')[0] == algo]
        if sel:
            keys = [k for k in sel[0] if all(k in s for s in sel)]
            print(f'{algo} mean after ({len(sel)} seeds): ' +
                  ', '.join(f'{k} {np.mean([s[k] for s in sel]):+.3f}' for k in keys))
    seeds = sorted({n.split('_s')[1] for n in rows})
    for k in ('delta_pool', 'dref_pool', 'win_heuristic'):
        diffs = [rows[f'dqn_s{s}']['after'][k] - rows[f'ddqn_s{s}']['after'][k] for s in seeds
                 if f'dqn_s{s}' in rows and f'ddqn_s{s}' in rows and k in rows[f'dqn_s{s}']['after']
                 and k in rows[f'ddqn_s{s}']['after']]
        if diffs:
            print(f'paired DQN - DDQN {k}: ' + ', '.join(f'{d:+.3f}' for d in diffs) + f' (mean {np.mean(diffs):+.3f})')
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=1))


if __name__ == '__main__':
    main()
