"""Train DQN or Double DQN on the sequential micro-step MDP (SPEC.md §6).

    python -m assignment.train_q --algo dqn --seed 1 --out-dir assignment/runs/q/dqn_s1

DQN and DDQN run exactly the same code; --algo only picks which of the two targets,
both computed on every batch, enters the loss.
"""
import torch  # noqa: F401  (first: see assignment/__init__.py)
import assignment.maps  # noqa: F401  (registers the new maps)

import argparse
import copy
import hashlib
import json
import math
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch.nn.functional as F

from assignment.config import TRAIN_MAPS, K, GAMMA, R_TRAIN
from assignment.seqmdp import MapTable, MicroState
from assignment.qnet import SeqQNet, collate, q_values, masked_max_argmax
from assignment.replay import Replay
from assignment.lockstep import Slot, SnapshotPool, pool_orders
from assignment.agents import greedy_index, HeuristicAgent


def assignment_sha256():
    root = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for p in sorted(root.rglob('*.py')):
        if 'runs' in p.parts or '__pycache__' in p.parts:
            continue
        h.update(str(p.relative_to(root)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()


class Collector:
    """N slots in lockstep against a fixed opponent; one batched actor forward per micro-step."""

    def __init__(self, tables, per_map, opponent, seed, replay, actor, gamma=GAMMA, nstep=1, explore_heuristic=0.0):
        self.tables = tables
        self.explore_heuristic = float(explore_heuristic)
        self.guides = {id(t): HeuristicAgent(t) for t in tables}
        self.gamma = gamma
        self.nstep = int(nstep)
        self.replay = replay
        self.actor = actor
        self.slots = []
        for mid, t in enumerate(tables):
            for k in range(per_map):
                idx = mid * per_map + k
                self.slots.append(Slot(mid, t, opponent, seed=[seed, 1000 + idx], first_seat=idx % 2))
        self.pending = [None] * len(self.slots)     # (s_fields, a, r) awaiting s' of the next turn
        self.nq = [deque() for _ in self.slots]      # n-step accumulators per slot: [map, s, a, R, G, kind]
        self.eps_rng = np.random.default_rng([seed, 1])
        self.pool = opponent if isinstance(opponent, SnapshotPool) else None   # self-play: batched opponent forwards
        self.stats = dict(transitions=0, turns=0, episodes=0, wins=0, draws=0, losses=0, orders=0, invalid=0,
                          stop_j0=0, decisions_j0=0, ep_len=0)
        self.recent = []    # (map_id, result) of recent episodes

    def emit(self, i, map_id, s_fields, a, r, gamma, s2_fields, mask2, kind):
        """Record one micro-step transition; with n > 1 turn it into n-step transitions.

        An n-step row stores R = sum_k (prod_{l<k} gamma_l) r_k and G = prod gamma_l over its n steps,
        and the state / legal mask n steps later; a terminal flushes every open row with G = 0."""
        self.stats['transitions'] += 1
        rep = self.replay
        if self.nstep == 1:
            rep.add(map_id, s_fields, a, r, gamma, s2_fields, mask2, kind)
            return
        q = self.nq[i]
        for e in q:
            e[3] += e[4] * r
            e[4] *= gamma
        q.append([map_id, s_fields, a, r, gamma, kind])
        if kind == 2:
            for e in q:
                rep.add(e[0], e[1], e[2], e[3], 0.0, None, mask2, 2)
            q.clear()
            return
        while len(q) >= self.nstep:
            e = q.popleft()
            rep.add(e[0], e[1], e[2], e[3], e[4], s2_fields, mask2, e[5])

    def turn(self, eps):
        slots, rep, st = self.slots, self.replay, self.stats
        micros = [MicroState(s.t, s.learner_obs()) for s in slots]
        legal = [m.legal() for m in micros]
        # complete the turn-boundary transitions of the previous turn
        for i, s in enumerate(slots):
            p = self.pending[i]
            if p is not None:
                self.emit(i, s.map_id, p[0], p[1], p[2], self.gamma, micros[i].fields(), legal[i], 1)
                self.pending[i] = None
        active = list(range(len(slots)))
        while active:
            explore = self.eps_rng.random(len(active)) < eps
            need_q = [i for i, e in zip(active, explore) if not e]
            qs = dict(zip(need_q, q_values(self.actor, [micros[i] for i in need_q]))) if need_q else {}
            still = []
            for i, e in zip(active, explore):
                m, L = micros[i], legal[i]
                if e:
                    if self.explore_heuristic > 0 and self.eps_rng.random() < self.explore_heuristic:
                        a = self.guides[id(m.t)].next_action(m)       # guided exploration (off-policy data)
                    else:
                        idx = np.flatnonzero(L)
                        a = int(idx[self.eps_rng.integers(len(idx))])
                else:
                    a = greedy_index(qs[i], L, slots[i].tie_rng)
                if m.j == 0:
                    st['decisions_j0'] += 1
                    st['stop_j0'] += int(a == m.t.STOP)
                s_fields = m.fields()
                cont = m.apply(a)
                if cont and not m.done():
                    legal[i] = m.legal()
                    self.emit(i, slots[i].map_id, s_fields, a, 0.0, 1.0, m.fields(), legal[i], 0)
                    still.append(i)
                else:
                    self.pending[i] = (s_fields, a)
            active = still
        opp_actions = pool_orders(slots) if self.pool is not None else [None] * len(slots)
        for i, s in enumerate(slots):
            m = micros[i]
            r, done, info = s.step(m.env_action(), opp_actions[i])
            st['turns'] += 1
            st['orders'] += len(m.orders)
            st['invalid'] += int(info['invalid_actions'])
            s_fields, a = self.pending[i]
            if done:
                t = s.t
                stop_only = np.zeros(t.A, dtype=bool)
                stop_only[t.STOP] = True
                self.emit(i, s.map_id, s_fields, a, r, 0.0, None, stop_only, 2)
                self.pending[i] = None
                st['episodes'] += 1
                st['ep_len'] += s.turn
                st['wins'] += int(s.result == 1)
                st['draws'] += int(s.result == 0)
                st['losses'] += int(s.result == -1)
                self.recent.append((s.map_id, s.result))
                s.episode += 1
                s.reset()
            else:
                self.pending[i] = (s_fields, a, r)     # completed at the next turn's j = 0


def dqn_update(online, target, opt, replay, batch_size, device, algo, rng, clip=10.0):
    idx = replay.sample(batch_size, rng)
    groups = replay.batch_groups(idx)
    gb_s = collate([(g[0], g[2]) for g in groups], device, [g[5] for g in groups])
    gb_s2 = collate([(g[0], g[3]) for g in groups], device, [g[4] for g in groups])
    q_s = online(gb_s)
    with torch.no_grad():
        q2_on = online(gb_s2)
        q2_tg = target(gb_s2)
    qsa, y_dqn, y_ddqn, maxq2, disagree, kinds = [], [], [], [], [], []
    for gi, (t, rows, _, _, m2, _) in enumerate(groups):
        a = torch.from_numpy(replay.a[rows].astype(np.int64)).to(device)
        r = torch.from_numpy(replay.r[rows]).to(device)
        gam = torch.from_numpy(replay.gamma[rows]).to(device)
        mask2 = torch.from_numpy(m2).to(device)
        qsa.append(q_s[gi].gather(1, a[:, None]).squeeze(1))
        tg_max, tg_arg = masked_max_argmax(q2_tg[gi], mask2)
        on_max, on_arg = masked_max_argmax(q2_on[gi], mask2)
        y_dqn.append(r + gam * tg_max)
        y_ddqn.append(r + gam * q2_tg[gi].gather(1, on_arg[:, None]).squeeze(1))
        maxq2.append(on_max)
        disagree.append((on_arg != tg_arg).float())
        kinds.append(torch.from_numpy(replay.kind[rows].astype(np.int64)).to(device))
    qsa, y_dqn, y_ddqn = torch.cat(qsa), torch.cat(y_dqn), torch.cat(y_ddqn)
    maxq2, disagree, kinds = torch.cat(maxq2), torch.cat(disagree), torch.cat(kinds)
    y = y_dqn if algo == 'dqn' else y_ddqn
    loss = F.smooth_l1_loss(qsa, y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    gnorm = torch.nn.utils.clip_grad_norm_(online.parameters(), clip)
    opt.step()
    with torch.no_grad():
        nonterm = kinds != 2
        gap = y_dqn - y_ddqn
        out = {
            'loss': loss.item(), 'gnorm': float(gnorm), 'q_sa': qsa.mean().item(), 'y_dqn': y_dqn.mean().item(),
            'y_ddqn': y_ddqn.mean().item(), 'gap': gap.mean().item(),
            'gap_max_abs': gap.abs().max().item(),
            'maxq_s2': maxq2[nonterm].mean().item() if nonterm.any() else float('nan'),
            'disagree': disagree[nonterm].mean().item() if nonterm.any() else float('nan'),
        }
        for k, name in ((0, 'in'), (1, 'bd'), (2, 'term')):
            sel = kinds == k
            if sel.any():
                out[f'q_sa_{name}'] = qsa[sel].mean().item()
                out[f'gap_{name}'] = gap[sel].mean().item()
    return out


def mean_dicts(ds):
    keys = set().union(*ds) if ds else set()
    return {k: float(np.nanmean([d[k] for d in ds if k in d])) for k in sorted(keys)}


def save_checkpoint(path, online, target, cfg, col, n_upd):
    torch.save({
        'q_state_dict': {k: v.detach().cpu() for k, v in online.state_dict().items()},
        'target_state_dict': {k: v.detach().cpu() for k, v in target.state_dict().items()},
        'config': cfg,
        'transitions': int(col.stats['transitions']), 'updates': int(n_upd),
        'learner_turns': int(col.stats['turns']), 'episodes': int(col.stats['episodes']),
    }, path)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--algo', choices=('dqn', 'ddqn'), required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--out-dir', required=True)
    p.add_argument('--transitions', type=int, default=2_000_000)
    p.add_argument('--maps', default=','.join(TRAIN_MAPS))
    p.add_argument('--per-map', type=int, default=5)
    p.add_argument('--opponent', default='seq_random')
    p.add_argument('--replay', type=int, default=500_000)
    p.add_argument('--warmup', type=int, default=20_000)
    p.add_argument('--batch', type=int, default=256)
    p.add_argument('--train-every', type=int, default=32)
    p.add_argument('--target-every', type=int, default=1000)
    p.add_argument('--eps-decay', type=int, default=300_000)
    p.add_argument('--eps-start', type=float, default=1.0,
                   help='initial epsilon (a fine-tune from --init-ckpt starts low, e.g. 0.05)')
    p.add_argument('--eps-end', type=float, default=0.05)
    p.add_argument('--init-ckpt', default=None,
                   help='start online, target and actor from the q_state_dict of this Q checkpoint (fine-tune)')
    p.add_argument('--pool-every', type=int, default=100_000,
                   help='with --opponent pool: add a frozen copy of the online net to the pool every N transitions')
    p.add_argument('--pool-eps', type=float, default=0.05, help='with --opponent pool: epsilon of the pool opponents')
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--gamma', type=float, default=GAMMA, help='discount per turn (1 inside a turn)')
    p.add_argument('--nstep', type=int, default=1, help='n-step returns over micro-steps (validated config: 1)')
    p.add_argument('--explore-heuristic', type=float, default=0.0,
                   help='fraction of exploratory actions taken from the heuristic instead of uniform')
    p.add_argument('--clip', type=float, default=10.0)
    p.add_argument('--hidden', type=int, default=128)
    p.add_argument('--dueling', action='store_true', help='dueling Q head (validated config: plain head)')
    p.add_argument('--ckpt-every', type=int, default=100_000)
    p.add_argument('--log-every', type=int, default=10_000)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--main', action='store_true', help='refuse to start on an uncommitted assignment/ tree')
    args = p.parse_args(argv)

    out = Path(args.out_dir)
    (out / 'checkpoints').mkdir(parents=True, exist_ok=True)
    if args.main:
        import subprocess
        dirty = subprocess.run(['git', 'status', '--porcelain', '--', 'assignment/'], capture_output=True,
                               text=True).stdout.strip()
        dirty = [l for l in dirty.splitlines() if '/runs/' not in l and 'assignment/results/' not in l]
        if dirty:
            raise SystemExit('assignment/ has uncommitted changes:\n' + '\n'.join(dirty))

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    maps = args.maps.split(',')
    tables = [MapTable(m, R_TRAIN) for m in maps]
    model_cfg = {'R': R_TRAIN, 'hidden_dim': args.hidden, 'num_layers': 3, 'dueling': bool(args.dueling)}
    online = SeqQNet(R_TRAIN, hidden_dim=args.hidden, dueling=args.dueling).to(device)
    if args.init_ckpt:
        init = torch.load(args.init_ckpt, map_location='cpu', weights_only=True)
        if dict(init['config']['model']) != model_cfg:
            raise SystemExit(f"--init-ckpt model {init['config']['model']} differs from this run's {model_cfg}")
        online.load_state_dict(init['q_state_dict'])     # the target starts as a copy of it, as after a sync
    target = copy.deepcopy(online)
    actor = SeqQNet(R_TRAIN, hidden_dim=args.hidden, dueling=args.dueling)
    actor.load_state_dict({k: v.cpu() for k, v in online.state_dict().items()})
    actor.eval()
    opt = torch.optim.Adam(online.parameters(), lr=args.lr)
    replay = Replay(args.replay, tables, R_TRAIN)
    opponent, pool = args.opponent, None
    if args.opponent == 'pool':
        # self-play against frozen snapshots of the learner; the first one is the starting network
        pool = opponent = SnapshotPool(model_cfg, epsilon=args.pool_eps)
        pool.add(online.state_dict(), 0)
        pool.save(out / 'pool', 0)
    col = Collector(tables, args.per_map, opponent, args.seed, replay, actor, gamma=args.gamma,
                    nstep=args.nstep, explore_heuristic=args.explore_heuristic)
    rng = np.random.default_rng([args.seed, 2])

    cfg = {'env': {'action_budget': K, 'max_turns': 100, 'map_names': maps, 'reward': 'RewardShapingConfig()',
                   'gamma_turn': float(args.gamma)},
           'model': model_cfg, 'algo': args.algo, 'seed': args.seed,
           'train': {k: (v if isinstance(v, (int, float, str, bool)) else str(v)) for k, v in vars(args).items()}}
    # Provenance at the START: the code this process runs (edits made while it trains must not be recorded).
    from parallel_risk.provenance import code_provenance
    provenance, code_hash = code_provenance(), assignment_sha256()
    cfg['provenance'] = {'code': provenance, 'assignment_sha256': code_hash}
    (out / 'config.json').write_text(json.dumps(cfg, indent=1, default=str))
    log = open(out / 'log.jsonl', 'a', encoding='utf-8')

    t_start = time.perf_counter()
    n_upd, last_train, next_ckpt, next_log = 0, 0, 0, args.log_every
    upd_window, sync_checks = [], []
    prev = dict(col.stats)
    t_log = time.perf_counter()
    save_checkpoint(out / 'checkpoints' / 'q_00000000.pt', online, target, cfg, col, n_upd)
    next_ckpt = args.ckpt_every
    next_pool = args.pool_every
    while col.stats['transitions'] < args.transitions:
        eps = max(args.eps_end, args.eps_start - (args.eps_start - args.eps_end) * col.stats['transitions'] / args.eps_decay)
        col.turn(eps)
        total = col.stats['transitions']
        if total >= args.warmup:
            while last_train + args.train_every <= total:
                last_train += args.train_every
                info = dqn_update(online, target, opt, replay, args.batch, device, args.algo, rng, args.clip)
                n_upd += 1
                if sync_checks and sync_checks[-1] == n_upd - 1:
                    # first update after a copy: online == target in its forwards, so y_DQN == y_DDQN
                    info['sync_gap_max_abs'] = info['gap_max_abs']
                upd_window.append(info)
                if n_upd % args.target_every == 0:
                    target.load_state_dict(online.state_dict())
                    sync_checks.append(n_upd)
                if not math.isfinite(info['loss']):
                    raise SystemExit(f'non-finite loss at update {n_upd}')
            actor.load_state_dict({k: v.detach().cpu() for k, v in online.state_dict().items()})
        else:
            last_train = total
        if total >= next_log:
            st = col.stats
            d = {k: st[k] - prev[k] for k in st}
            dt = time.perf_counter() - t_log
            recent = col.recent[-400:]
            per_map = {}
            for mid, res in recent:
                per_map.setdefault(maps[mid], []).append(res)
            rec = {'type': 'progress', 'transitions': total, 'updates': n_upd, 'eps': eps,
                   'wall': time.perf_counter() - t_start, 'trans_per_s': d['transitions'] / dt,
                   'upd_per_s': len(upd_window) / dt if upd_window else 0.0,
                   'win': d['wins'] / max(1, d['episodes']), 'draw': d['draws'] / max(1, d['episodes']),
                   'episodes': d['episodes'], 'ep_len': d['ep_len'] / max(1, d['episodes']),
                   'orders_per_turn': d['orders'] / max(1, d['turns']),
                   'invalid_rate': d['invalid'] / max(1, d['orders']),
                   'stop_j0': d['stop_j0'] / max(1, d['decisions_j0']),
                   'pool_size': len(pool) if pool is not None else 0,
                   'win_recent_by_map': {m: float(np.mean([r == 1 for r in v])) for m, v in per_map.items()}}
            if upd_window:
                rec['upd'] = mean_dicts(upd_window)
            log.write(json.dumps(rec) + '\n')
            log.flush()
            print(f"[{args.algo} s{args.seed}] {total:>8d} tr  {n_upd:>6d} upd  eps {eps:.2f}  "
                  f"win {rec['win']:.2f} draw {rec['draw']:.2f}  len {rec['ep_len']:.1f}  "
                  f"{rec['trans_per_s']:.0f} tr/s  "
                  + (f"q {rec['upd']['q_sa']:+.3f} yDQN-yDDQN {rec['upd']['gap']:+.4f} loss {rec['upd']['loss']:.4f}"
                     if upd_window else ''), flush=True)
            prev = dict(st)
            upd_window = []
            t_log = time.perf_counter()
            next_log += args.log_every
        if total >= next_ckpt:
            save_checkpoint(out / 'checkpoints' / f'q_{next_ckpt:08d}.pt', online, target, cfg, col, n_upd)
            next_ckpt += args.ckpt_every
        if pool is not None and total >= next_pool and total < args.transitions:
            # freeze the current online net; episodes that start from now on can draw it
            pool.add(online.state_dict(), total)
            pool.save(out / 'pool', len(pool) - 1)
            next_pool += args.pool_every
    save_checkpoint(out / 'checkpoints' / 'final.pt', online, target, cfg, col, n_upd)
    wall = time.perf_counter() - t_start
    results = {'config': cfg, 'wall_clock_s': wall, 'transitions': int(col.stats['transitions']),
               'updates': n_upd, 'learner_turns': int(col.stats['turns']), 'episodes': int(col.stats['episodes']),
               'provenance': provenance, 'assignment_sha256': code_hash}
    if pool is not None:
        results['pool_added_at'] = pool.added_at
    (out / 'results.json').write_text(json.dumps(results, indent=1, default=str))
    print(f'done: {wall:.0f} s, {n_upd} updates')


if __name__ == '__main__':
    main()
