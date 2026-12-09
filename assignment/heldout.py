"""The fixed held-out state set S_ref and its Monte Carlo ground truth (SPEC.md §9.3).

    python -m assignment.heldout generate                      # once: assignment/data/heldout_states.npz
    python -m assignment.heldout measure --ckpt A.pt B.pt ...  # max Q on S_ref (+ --mc M for rollouts)

Generation (fixed rule, independent of any checkpoint): 30 games per training map with
fixed seeds; in half of them the learner seat is played by seq_random, in the other half
by heuristic; the opponent is always seq_random and seats alternate. From each game one
turn-start state is taken, at a turn drawn uniformly in [0, length - 1]. 8 maps x 30 = 240.

Monte Carlo: V_MC(s) = mean over M greedy rollouts of the checkpoint against seq_random
from s to the end of the game; rollout m of state i uses the seed 20_000_000 + 1_000 i + m.
"""
import torch  # noqa: F401
import assignment.maps  # noqa: F401

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from assignment.config import TRAIN_MAPS, GAMMA, R_TRAIN
from assignment.seqmdp import MapTable, MicroState
from assignment.lockstep import Slot, SEATS, PoolOpponent, pool_orders
from assignment.agents import SeqRandomAgent, HeuristicAgent, greedy_index
from assignment.qnet import load_qnet, q_values
from assignment.evaluate import discounted_returns

DATA = Path(__file__).resolve().parent / 'data' / 'heldout_states.npz'
GEN_SEED0 = 30_000_000
MC_SEED0 = 20_000_000
GAMES_PER_MAP = 30


def generate(path=DATA):
    rows = []
    for mi, m in enumerate(TRAIN_MAPS):
        t = MapTable(m, R_TRAIN)
        for g in range(GAMES_PER_MAP):
            seed = GEN_SEED0 + 1000 * mi + g
            slot = Slot(mi, t, 'seq_random', seed=seed, first_seat=g % 2)
            player = SeqRandomAgent(t) if g < GAMES_PER_MAP // 2 else HeuristicAgent(t)
            rng = np.random.default_rng([seed, 7])
            states = []
            while True:
                gs = slot.env.game_state
                states.append((gs['territory_ownership'].copy(), gs['territory_troops'].copy(),
                               int(gs['turn_number'])))
                r, done, _ = slot.step(player.orders(slot.learner_obs(), rng))
                if done:
                    break
            own, troops, turn = states[int(rng.integers(len(states)))]
            rows.append((mi, SEATS.index(slot.seat), own, troops, turn,
                         'seq_random' if g < GAMES_PER_MAP // 2 else 'heuristic'))
    nmax = max(MapTable(m, R_TRAIN).n for m in TRAIN_MAPS)
    own = np.full((len(rows), nmax), -1, np.int8)
    troops = np.zeros((len(rows), nmax), np.int32)
    for k, r in enumerate(rows):
        own[k, :len(r[2])] = r[2]
        troops[k, :len(r[3])] = r[3]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, map_id=np.array([r[0] for r in rows], np.int16), seat=np.array([r[1] for r in rows], np.int8),
             own=own, troops=troops, turn=np.array([r[4] for r in rows], np.int16),
             source=np.array([r[5] for r in rows]), maps=np.array(TRAIN_MAPS))
    return path


def sha256(path=DATA):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path=DATA):
    d = np.load(path)
    maps = [str(m) for m in d['maps']]
    out = []
    for k in range(len(d['map_id'])):
        m = maps[int(d['map_id'][k])]
        n = MapTable(m, R_TRAIN).n
        out.append({'i': k, 'map': m, 'seat': SEATS[int(d['seat'][k])], 'own': d['own'][k, :n].copy(),
                    'troops': d['troops'][k, :n].copy(), 'turn': int(d['turn'][k]), 'source': str(d['source'][k])})
    return out


def _slot_at(state, tables, seed, opponent='seq_random'):
    t = tables[state['map']]
    slot = Slot(0, t, opponent, seed=seed)
    slot.restore(state['own'], state['troops'], state['turn'], state['seat'])
    return slot


def max_q(net, states, R=R_TRAIN):
    """max_a Q(s, a) at j = 0 for every state of S_ref."""
    tables = {m: MapTable(m, R) for m in TRAIN_MAPS}
    micros = [MicroState(tables[s['map']], _slot_at(s, tables, 0).learner_obs()) for s in states]
    qs = q_values(net, micros)
    return np.array([float(q[m.legal()].max()) for q, m in zip(qs, micros)])


def monte_carlo(net, states, M, gamma=GAMMA, R=R_TRAIN, chunk=384, opponent='seq_random'):
    """V_MC per state: mean discounted return of M greedy rollouts vs `opponent` (seq_random). Returns (mean, se)."""
    tables = {m: MapTable(m, R) for m in TRAIN_MAPS}
    jobs = [(si, m) for si in range(len(states)) for m in range(M)]
    rets = np.zeros((len(states), M))
    for c0 in range(0, len(jobs), chunk):
        part = jobs[c0:c0 + chunk]
        slots = [_slot_at(states[si], tables, MC_SEED0 + 1000 * states[si]['i'] + m, opponent) for si, m in part]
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
                    a = greedy_index(q, legal[i], slots[i].tie_rng)
                    if micros[i].apply(a) and not micros[i].done():
                        legal[i] = micros[i].legal()
                        still.append(i)
                active = still
            nxt = []
            oa = dict(zip(live, pool_orders([slots[i] for i in live]))) if pooled else {}
            for i in live:
                r, done, _ = slots[i].step(micros[i].env_action(), oa.get(i))
                if not done:
                    nxt.append(i)
            live = nxt
        for k, (si, m) in enumerate(part):
            rets[si, m] = discounted_returns(slots[k].rewards, gamma)[0]
    return rets.mean(1), rets.std(1, ddof=1) / np.sqrt(M), rets


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=('generate', 'measure'))
    p.add_argument('--ckpt', nargs='*', default=[])
    p.add_argument('--mc', type=int, default=0, help='Monte Carlo rollouts per state (0 = only max Q)')
    p.add_argument('--out', default=None)
    p.add_argument('--threads', type=int, default=4)
    args = p.parse_args(argv)
    torch.set_num_threads(args.threads)
    if args.cmd == 'generate':
        path = generate()
        print('wrote', path, 'sha256', sha256(path))
        return
    states = load()
    res = {'heldout_sha256': sha256(), 'checkpoints': {}}
    for path in args.ckpt:
        net, ckpt = load_qnet(path)
        gamma = float(ckpt['config']['env'].get('gamma_turn', GAMMA))
        mq = max_q(net, states)
        entry = {'transitions': ckpt.get('transitions'), 'max_q': mq.tolist()}
        line = f'{path}: mean max Q {mq.mean():+.3f}'
        if args.mc:
            v, se, _ = monte_carlo(net, states, args.mc, gamma)
            entry.update({'v_mc': v.tolist(), 'v_mc_se': se.tolist(), 'mc_rollouts': args.mc})
            line += f'  V_MC {v.mean():+.3f}  Delta_ref {np.mean(mq - v):+.3f}'
        res['checkpoints'][path] = entry
        print(line, flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(res))


if __name__ == '__main__':
    main()
