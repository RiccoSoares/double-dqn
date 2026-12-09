"""Greedy evaluation of Q checkpoints (and PPO checkpoints) against fixed opponents (SPEC.md §9.2).

    python -m assignment.evaluate --ckpt RUN/checkpoints/q_00600000.pt --opponent seq_random --games 50

For every learner decision it can record max Q, the second-best Q, Q(STOP), |L(s)|, the
chosen action's kind/bin/count; per turn the reward and rejected orders; per game the
result and length. The ground truth at a turn-start state is the realised discounted
return G_t = sum_i gamma^i r_{t+i} (gamma per turn from the checkpoint, 0.95) to the end of the game (the turn limit is terminal),
exactly the quantity the Q targets estimate.

Common random numbers: game g of the map with index i (in ALL_MAPS) uses the seed
10_000_000 + 1_000 i + g for the slot's shuffle stream, opponent and tie-breaks, for
every checkpoint, run and algorithm; the learner plays agent_0 when g is even.
"""
import torch  # noqa: F401
import assignment.maps  # noqa: F401

import argparse
import json
from pathlib import Path

import numpy as np

from assignment.config import TRAIN_MAPS, T2_MAPS, GAMMA, K, NB
from assignment.seqmdp import MapTable, MicroState
from assignment.qnet import load_qnet, q_values
from assignment.lockstep import Slot, PoolOpponent, pool_orders
from assignment.agents import greedy_index

ALL_MAPS = tuple(TRAIN_MAPS) + tuple(T2_MAPS)
MAP_INDEX = {m: i for i, m in enumerate(ALL_MAPS)}
SEED0 = 10_000_000
KIND_CODES = {'stop': 0, 'deploy': 1, 'transfer': 2, 'attack': 3}


def discounted_returns(rewards, gamma=GAMMA):
    G, out = 0.0, []
    for r in reversed(rewards):
        G = r + gamma * G
        out.append(G)
    return out[::-1]


def play_q_games(net, R, maps, opponent, games, seed0=SEED0, record=False, chunk=320, epsilon=0.0, gamma=GAMMA):
    """Greedy games of net vs opponent. Returns a list of per-game dicts (and per-decision records)."""
    tables = {m: MapTable(m, R) for m in maps}
    jobs = [(m, g) for m in maps for g in range(games)]
    out = []
    for c0 in range(0, len(jobs), chunk):
        part = jobs[c0:c0 + chunk]
        slots = [Slot(MAP_INDEX[m], tables[m], opponent, seed=seed0 + 1000 * MAP_INDEX[m] + g, first_seat=g % 2)
                 for m, g in part]
        recs = [{'map': m, 'game': g, 'seat': slots[k].seat, 'q0': [], 'rewards': [], 'invalid': [],
                 'orders': [], 'dec': []} for k, (m, g) in enumerate(part)]
        pooled = isinstance(slots[0].opp, PoolOpponent)
        live = list(range(len(slots)))
        while live:
            micros = {i: MicroState(slots[i].t, slots[i].learner_obs()) for i in live}
            legal = {i: micros[i].legal() for i in live}
            active = list(live)
            while active:
                qs = q_values(net, [micros[i] for i in active])
                still = []
                for i, q in zip(active, qs):
                    m, L = micros[i], legal[i]
                    s = slots[i]
                    if epsilon > 0 and s.tie_rng.random() < epsilon:
                        idx = np.flatnonzero(L)
                        a = int(idx[s.tie_rng.integers(len(idx))])
                    else:
                        a = greedy_index(q, L, s.tie_rng)
                    ql = q[L]
                    if m.j == 0:
                        recs[i]['q0'].append(float(ql.max()))
                    if record:
                        srt = np.sort(ql)
                        kind = m.t.decode(a)
                        if kind[0] == 'stop':
                            code, k, cnt = 0, 0, 0
                        elif kind[0] == 'deploy':
                            code, k = 1, kind[2]
                            cnt = (k * m.rem + NB - 1) // NB
                        else:
                            _, e, u, v, k = kind
                            code = 3 if m.own[v] == -1 else 2
                            cnt = (k * max(0, int(m.troops[u]) - 1 - int(m.out[u])) + NB - 1) // NB
                        recs[i]['dec'].append((s.turn, m.j, float(srt[-1]), float(srt[-2]) if len(srt) > 1 else np.nan,
                                               float(q[m.t.STOP]), int(L.sum()), code, k, cnt))
                    cont = m.apply(a)
                    if cont and not m.done():
                        legal[i] = m.legal()
                        still.append(i)
                active = still
            nxt = []
            oa = dict(zip(live, pool_orders([slots[i] for i in live]))) if pooled else {}
            for i in live:
                r, done, info = slots[i].step(micros[i].env_action(), oa.get(i))
                recs[i]['rewards'].append(r)
                recs[i]['invalid'].append(int(info['invalid_actions']))
                recs[i]['orders'].append(len(micros[i].orders))
                if done:
                    recs[i]['result'] = slots[i].result
                    recs[i]['turns'] = slots[i].turn
                else:
                    nxt.append(i)
            live = nxt
        for rec in recs:
            rec['G'] = discounted_returns(rec['rewards'], gamma)
        out.extend(recs)
    return out


def play_policy_games(ckpt_path, maps, opponent, games, seed0=SEED0, gamma=GAMMA, deterministic=False):
    """PPO (GNNAgent) games vs a fixed opponent, with the same seeds as play_q_games.

    Played one game at a time: the policy samples with torch's global generator, which is
    seeded per game (seed of the game), so the games are reproducible."""
    from parallel_risk.env.map_config import MapRegistry
    from parallel_risk.agents.gnn_agent import GNNAgent
    from assignment.config import R_TRAIN
    out = []
    for m in maps:
        table = MapTable(m, R_TRAIN)
        agent = GNNAgent.from_checkpoint(ckpt_path, MapRegistry.get(m), device='cpu', deterministic=deterministic)
        for g in range(games):
            seed = seed0 + 1000 * MAP_INDEX[m] + g
            slot = Slot(MAP_INDEX[m], table, opponent, seed=seed, first_seat=g % 2)
            torch.manual_seed(seed)
            rec = {'map': m, 'game': g, 'seat': slot.seat, 'q0': [], 'rewards': [], 'invalid': [], 'orders': []}
            while True:
                act = agent.get_action(slot.learner_obs())
                r, done, info = slot.step(act)
                rec['rewards'].append(r)
                rec['invalid'].append(int(info['invalid_actions']))
                rec['orders'].append(int(act['num_actions']))
                if done:
                    rec['result'], rec['turns'] = slot.result, slot.turn
                    break
            rec['G'] = discounted_returns(rec['rewards'], gamma)
            out.append(rec)
    return out


def summarize(recs):
    """Per-map and pooled numbers: W/D/L, length, V_hat (mean max Q at j=0), V (mean G there), Delta."""
    by_map = {}
    for r in recs:
        by_map.setdefault(r['map'], []).append(r)
    summ = {}
    for m, rs in by_map.items():
        res = np.array([r['result'] for r in rs])
        q0 = np.array([q for r in rs for q in r['q0']], dtype=float)
        G = np.array([x for r in rs for x in (r['G'][:len(r['q0'])] if r['q0'] else r['G'])], dtype=float)
        orders = sum(sum(r['orders']) for r in rs)
        inval = sum(sum(r['invalid']) for r in rs)
        summ[m] = {'games': len(rs), 'win': float((res == 1).mean()), 'draw': float((res == 0).mean()),
                   'loss': float((res == -1).mean()), 'turns': float(np.mean([r['turns'] for r in rs])),
                   'V_hat': float(q0.mean()) if len(q0) else float('nan'), 'V': float(G.mean()),
                   'Delta': float(q0.mean() - G.mean()) if len(q0) else float('nan'),
                   'states': int(len(q0)), 'orders_per_turn': orders / max(1, sum(len(r['orders']) for r in rs)),
                   'invalid_rate': inval / max(1, orders)}
    keys = ('win', 'draw', 'loss', 'turns', 'V_hat', 'V', 'Delta')
    summ['_mean'] = {k: float(np.mean([summ[m][k] for m in by_map])) for k in keys}
    return summ


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', nargs='+', required=True)
    p.add_argument('--opponent', default='seq_random')
    p.add_argument('--maps', default=','.join(TRAIN_MAPS))
    p.add_argument('--games', type=int, default=50)
    p.add_argument('--R', type=int, default=None, help='region width to play with (default: as trained)')
    p.add_argument('--out', default=None)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--kind', choices=('q', 'ppo'), default='q')
    args = p.parse_args(argv)
    torch.set_num_threads(args.threads)
    maps = args.maps.split(',')
    allsum = {}
    for path in args.ckpt:
        if args.kind == 'ppo':
            recs = play_policy_games(path, maps, args.opponent, args.games)
            s = summarize(recs)
            allsum[path] = {'summary': s}
            mean = s['_mean']
            print(f"{path}: win {mean['win']:.2f} draw {mean['draw']:.2f} turns {mean['turns']:.1f}", flush=True)
            print('   ' + ' | '.join(f"{m} W{s[m]['win']:.2f} D{s[m]['draw']:.2f}" for m in maps), flush=True)
            continue
        net, ckpt = load_qnet(path, R=args.R)
        R = net.R
        gamma = float(ckpt['config']['env'].get('gamma_turn', GAMMA))
        recs = play_q_games(net, R, maps, args.opponent, args.games, gamma=gamma)
        s = summarize(recs)
        allsum[path] = {'transitions': ckpt.get('transitions'), 'summary': s}
        mean = s['_mean']
        print(f"{Path(path).parent.parent.name}/{Path(path).name} tr={ckpt.get('transitions')}: "
              f"win {mean['win']:.2f} draw {mean['draw']:.2f} | V_hat {mean['V_hat']:+.3f} V {mean['V']:+.3f} "
              f"Delta {mean['Delta']:+.3f}", flush=True)
        print('   ' + ' | '.join(f"{m} W{s[m]['win']:.2f} Q{s[m]['V_hat']:+.2f} G{s[m]['V']:+.2f}" for m in maps),
              flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(allsum, indent=1))


if __name__ == '__main__':
    main()
