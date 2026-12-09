"""Evaluate every checkpoint of a set of runs in parallel (SPEC.md §9.2, §9.3).

    python -m assignment.eval_runs --runs assignment/runs/main/* --workers 14 [--mc-at 500000,1000000,2000000]

Per checkpoint it writes RUN/eval/<checkpoint>.json with:
  - greedy games vs seq_random (100 per training map) and vs masked_random (25 per map);
    for the final checkpoint also vs heuristic (50 per map) — per-map W/D/L, V_hat, V, Delta;
  - max Q on S_ref, and V_MC on S_ref at the checkpoints listed in --mc-at (and final).
Existing files are skipped, so a killed evaluation resumes. One process per checkpoint, one torch thread.

With --vs-pool, a self-play run (train_q --opponent pool, snapshots in RUN/pool) is also evaluated against its
own final pool: greedy games (key 'pool' under 'opponents') and, where V_MC is computed, V_MC on S_ref against
the pool ('sref_v_mc_pool'). The Q of such a run estimates values against the pool, not against seq_random.
"""
import torch  # noqa: F401
import assignment.maps  # noqa: F401

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

from assignment.config import TRAIN_MAPS, GAMMA


def _task(job):
    import torch as _t
    _t.set_num_threads(1)
    from assignment.qnet import load_qnet
    from assignment.evaluate import play_q_games, summarize
    from assignment import heldout
    ckpt_path, out_path, games, mc = job['ckpt'], job['out'], job['games'], job['mc']
    t0 = time.perf_counter()
    net, ck = load_qnet(ckpt_path)
    gamma = float(ck['config']['env'].get('gamma_turn', GAMMA))
    res = {'checkpoint': ckpt_path, 'transitions': ck.get('transitions'), 'updates': ck.get('updates'),
           'learner_turns': ck.get('learner_turns'), 'gamma': gamma, 'opponents': {}}
    for opp, n in (('seq_random', games), ('masked_random', max(1, games // 4))) + \
            ((('heuristic', max(1, games // 2)),) if job['final'] else ()):
        recs = play_q_games(net, net.R, list(TRAIN_MAPS), opp, n, gamma=gamma, record=(opp == 'seq_random'))
        res['opponents'][opp] = summarize(recs)
        if opp == 'seq_random':
            # per-decision arrays for the analysis (P5, P6): one row per learner decision
            rows = []
            for r in recs:
                Gt = r['G']
                for (turn, j, mx, m2, qstop, nl, code, k, cnt) in r['dec']:
                    rows.append((TRAIN_MAPS.index(r['map']), r['game'], turn, j, mx, m2, qstop, nl, code, k, cnt,
                                 Gt[turn] if turn < len(Gt) else np.nan))
            np.save(Path(out_path).with_suffix('.dec.npy'), np.array(rows, dtype=np.float32))
    if job.get('pool'):
        recs = play_q_games(net, net.R, list(TRAIN_MAPS), 'pool:' + job['pool'], games, gamma=gamma)
        res['opponents']['pool'] = summarize(recs)
    states = heldout.load()
    res['sref_sha256'] = heldout.sha256()
    res['sref_max_q'] = heldout.max_q(net, states).tolist()
    if mc:
        v, se, _ = heldout.monte_carlo(net, states, mc, gamma)
        res['sref_v_mc'] = v.tolist()
        res['sref_v_mc_se'] = se.tolist()
        res['sref_mc_rollouts'] = mc
        if job.get('pool'):
            v, se, _ = heldout.monte_carlo(net, states, mc, gamma, opponent='pool:' + job['pool'])
            res['sref_v_mc_pool'] = v.tolist()
            res['sref_v_mc_pool_se'] = se.tolist()
    if job['final']:
        # the per-state scatter (SPEC 9.3): 10 states per map (5 from seq_random games, 5 from heuristic games),
        # 256 rollouts each; heldout.load() keeps the generation order (30 per map, the first 15 from seq_random)
        sub = [k for k in range(len(states)) if k % 30 < 5 or 15 <= k % 30 < 20]
        v2, se2, _ = heldout.monte_carlo(net, [states[k] for k in sub], 256, gamma)
        res['sref_sub_idx'] = sub
        res['sref_v_mc256'] = v2.tolist()
        res['sref_v_mc256_se'] = se2.tolist()
    res['seconds'] = time.perf_counter() - t0
    Path(out_path).write_text(json.dumps(res))
    return ckpt_path, res['seconds']


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--runs', nargs='+', required=True)
    p.add_argument('--workers', type=int, default=14)
    p.add_argument('--games', type=int, default=100)
    p.add_argument('--mc-at', default='500000,1000000,2000000')
    p.add_argument('--mc', type=int, default=64)
    p.add_argument('--only-final', action='store_true')
    p.add_argument('--vs-pool', action='store_true', help='also play self-play runs against their RUN/pool')
    args = p.parse_args(argv)
    mc_at = {int(x) for x in args.mc_at.split(',') if x}
    jobs = []
    for run in args.runs:
        run = Path(run)
        cks = sorted((run / 'checkpoints').glob('q_*.pt'))
        final = run / 'checkpoints' / 'final.pt'
        if final.exists():
            cks.append(final)
        if final.exists():
            # the last periodic checkpoint is written at the same step as final.pt: evaluate it once, as final
            fin_upd = torch.load(final, map_location='cpu', weights_only=True)['updates']
            cks = [c for c in cks if c == final or
                   torch.load(c, map_location='cpu', weights_only=True)['updates'] != fin_upd]
        if args.only_final:
            cks = [final] if final.exists() else cks[-1:]
        (run / 'eval').mkdir(exist_ok=True)
        for c in cks:
            out = run / 'eval' / (c.stem + '.json')
            if out.exists():
                continue
            is_final = c.name == 'final.pt'
            step = None if is_final else int(c.stem.split('_')[1])
            jobs.append({'ckpt': str(c), 'out': str(out), 'games': args.games, 'final': is_final,
                         'mc': args.mc if (is_final or step in mc_at) else 0,
                         'pool': str(run / 'pool') if args.vs_pool and (run / 'pool').is_dir() else None})
    print(f'{len(jobs)} checkpoints to evaluate', flush=True)
    # heavy jobs (with Monte Carlo) first
    jobs.sort(key=lambda j: -j['mc'])
    ctx = mp.get_context('spawn')
    with ctx.Pool(args.workers) as pool:
        for k, (c, s) in enumerate(pool.imap_unordered(_task, jobs), 1):
            print(f'[{k}/{len(jobs)}] {c} ({s:.0f}s)', flush=True)


if __name__ == '__main__':
    main()
