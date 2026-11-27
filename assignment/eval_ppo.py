"""Evaluate PPO checkpoints against the fixed opponents with the Q arms' seeds (SPEC.md §8.3).

    python -m assignment.eval_ppo --runs assignment/runs/ppo/s1 assignment/runs/ppo/s2 ... --every 50 \
        --out assignment/results/ppo_eval.json

Output: {opponent: {seed: {seat_turns: mean win rate over the training maps}}, 'detail': {...}} where
seat_turns = 3840 x iteration (one PPO iteration collects 1 920 env steps = 3 840 seat-turns).
The policy samples (stochastic), as in the research tournaments.
"""
import torch  # noqa: F401
import assignment.maps  # noqa: F401

import argparse
import json
import multiprocessing as mp
import re
from pathlib import Path

from assignment.config import TRAIN_MAPS

SEAT_TURNS_PER_ITER = 3840


def _task(job):
    import torch as _t
    _t.set_num_threads(1)
    from assignment.evaluate import play_policy_games, summarize
    res = {}
    for opp, games in job['opps']:
        res[opp] = summarize(play_policy_games(job['ckpt'], list(TRAIN_MAPS), opp, games))
    return job, res


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--runs', nargs='+', required=True)
    p.add_argument('--every', type=int, default=50)
    p.add_argument('--games', type=int, default=100)
    p.add_argument('--workers', type=int, default=14)
    p.add_argument('--out', required=True)
    p.add_argument('--q-runs', nargs='*', default=[],
                   help='main Q runs: ppo_eq is the PPO checkpoint whose seat-turns are closest to their median '
                        'learner turns (SPEC 8.2)')
    args = p.parse_args(argv)
    it_eq, med = None, None
    if args.q_runs:
        import numpy as np
        turns = [json.loads((Path(r) / 'results.json').read_text())['learner_turns'] for r in args.q_runs]
        med = float(np.median(turns))
        it_eq = 10 * int(round(med / (SEAT_TURNS_PER_ITER * 10)))
        print(f'Q median learner turns {med:.0f} -> ppo_eq at iteration {it_eq}', flush=True)
    jobs = []
    for run in args.runs:
        run = Path(run)
        seed = int(re.sub(r'\D', '', run.name) or 0)       # run directories are named s<seed>
        if (run / 'results.json').exists():
            try:
                seed = int(json.loads((run / 'results.json').read_text())['args']['seed'])
            except (KeyError, TypeError, ValueError):
                pass
        ck_dir = next(run.glob('K*/checkpoints'))
        for c in sorted(ck_dir.glob('checkpoint_*.pt')):
            it = int(c.stem.split('_')[1])
            is_eq = it_eq is not None and it == it_eq
            if it % args.every == 0 or is_eq:
                opps = [('seq_random', args.games), ('masked_random', args.games // 4)]
                if is_eq:
                    opps.append(('heuristic', args.games // 2))
                jobs.append({'ckpt': str(c), 'seed': str(seed), 'iteration': it, 'eq': is_eq, 'opps': opps})
        final = ck_dir / 'final.pt'
        if final.exists():
            fin_it = torch.load(final, map_location='cpu', weights_only=False).get('iteration')
            jobs.append({'ckpt': str(final), 'seed': str(seed), 'iteration': int(fin_it) if fin_it else -1,
                         'final': True, 'opps': [('seq_random', args.games), ('masked_random', args.games // 4),
                                                 ('heuristic', args.games // 2)]})
    print(f'{len(jobs)} PPO checkpoints', flush=True)
    out = {'seq_random': {}, 'masked_random': {}, 'heuristic': {}, 'detail': [], 'it_eq': it_eq,
           'q_median_learner_turns': med}
    ctx = mp.get_context('spawn')
    with ctx.Pool(args.workers) as pool:
        for job, res in pool.imap_unordered(_task, jobs):
            x = str(job['iteration'] * SEAT_TURNS_PER_ITER)
            for opp, s in res.items():
                if opp != 'heuristic' or job.get('final'):
                    out[opp].setdefault(job['seed'], {})[x] = s['_mean']['win']
            out['detail'].append({'checkpoint': job['ckpt'], 'seed': job['seed'], 'iteration': job['iteration'],
                                  'final': job.get('final', False), 'eq': job.get('eq', False), 'summary': res})
            print(f"{job['ckpt']}: " + ', '.join(f"{o} {s['_mean']['win']:.2f}" for o, s in res.items()), flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
