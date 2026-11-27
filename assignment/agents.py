"""Agents on the sequential action set (SPEC.md §7, §10.2).

All of them build their turn with seqmdp.MicroState, so they only ever send orders
that are legal under the sequential masks.

- SeqRandomAgent: at each micro-step a uniform legal action (STOP included), until STOP
  or K orders. The fixed training opponent of DQN/DDQN.
- HeuristicAgent: deterministic rules (deploy everything on the strongest frontier node,
  then captures by margin, then interior troops forward).
- QAgent: greedy on a SeqQNet, ties broken uniformly at random; optional epsilon.
"""
from collections import deque

import numpy as np

from assignment.config import ENV_ROWS, NB
from assignment.seqmdp import MicroState


def _rng_choice(rng, idx):
    """Uniform element of the int array idx with a numpy Generator, or the global np.random if rng is None."""
    if rng is None:
        return int(idx[np.random.randint(len(idx))])
    return int(idx[rng.integers(len(idx))])


class SeqRandomAgent:
    def __init__(self, table):
        self.t = table

    def orders(self, obs, rng=None):
        ms = MicroState(self.t, obs)
        while not ms.done():
            a = _rng_choice(rng, np.flatnonzero(ms.legal()))
            if not ms.apply(a):
                break
        return ms.env_action(ENV_ROWS)


class HeuristicAgent:
    def __init__(self, table):
        self.t = table
        n = table.n
        self.nbrs = [np.flatnonzero(table.cfg.adjacency_matrix[u] == 1) for u in range(n)]

    def _dist_to_enemy(self, own):
        n = self.t.n
        dist = np.full(n, 10 ** 6)
        q = deque()
        for v in range(n):
            if own[v] == -1:
                dist[v] = 0
                q.append(v)
        while q:
            u = q.popleft()
            for v in self.nbrs[u]:
                if dist[v] > dist[u] + 1:
                    dist[v] = dist[u] + 1
                    q.append(v)
        return dist

    def next_action(self, ms):
        """The heuristic's action at micro-state ms (any orders already in ms count); STOP if none applies.

        1. income left: deploy all of it on the strongest frontier node;
        2. else the capture with the largest margin int(0.7 c) - t0[v] >= 0 on a target not yet attacked
           this turn, with all available troops;
        3. else move all available troops of one interior node to the own neighbour closest to an enemy;
        4. else STOP."""
        t = self.t
        own, t0 = ms.own, ms.troops
        frontier = [u for u in range(t.n) if own[u] == 1 and any(own[v] == -1 for v in self.nbrs[u])]
        attacked = {v for (u, v, c) in ms.orders if u != v and own[v] == -1}
        moved = {u for (u, v, c) in ms.orders if u != v and own[v] == 1}
        if ms.rem >= 1:
            pool = frontier or [u for u in range(t.n) if own[u] == 1]
            u = max(pool, key=lambda u: (t0[u], -u))
            return t.deploy_index(u, NB)
        best = None
        for e in range(t.E):
            u, v = int(t.src[e]), int(t.dst[e])
            if own[u] != 1 or own[v] != -1 or v in attacked:
                continue
            c = max(0, int(t0[u]) - 1 - int(ms.out[u]))
            if c < 1:
                continue
            margin = int(c * 0.7) - int(t0[v])
            if margin >= 0 and (best is None or margin > best[0]):
                best = (margin, e)
        if best is not None:
            return t.move_index(best[1], NB)
        dist = self._dist_to_enemy(own)
        for u in range(t.n):
            if own[u] != 1 or u in moved or u in frontier:
                continue
            if max(0, int(t0[u]) - 1 - int(ms.out[u])) < 1:
                continue
            cands = [int(w) for w in self.nbrs[u] if own[w] == 1]
            if not cands:
                continue
            w = min(cands, key=lambda w: (dist[w], w))
            if dist[w] >= dist[u]:
                continue
            return t.move_index(t.edge_id[(u, w)], NB)
        return t.STOP

    def orders(self, obs, rng=None):
        t = self.t
        ms = MicroState(t, obs)
        while not ms.done():
            a = self.next_action(ms)
            if a == t.STOP:
                break
            if not ms.legal()[a]:     # cannot happen by construction
                raise RuntimeError(f'heuristic chose an illegal action {t.decode(a)} on {t.name}')
            ms.apply(a)
        return ms.env_action(ENV_ROWS)

def greedy_index(q, legal, rng=None, tol=1e-6):
    """argmax of q over legal entries, ties (|q - max| <= tol) broken uniformly."""
    idx = np.flatnonzero(legal)
    ql = q[idx]
    best = idx[ql >= ql.max() - tol]
    if len(best) == 1:
        return int(best[0])
    return _rng_choice(rng, best)


class QAgent:
    """Greedy (or epsilon-greedy) play of a SeqQNet on one map; act() is the round-robin interface."""

    def __init__(self, net, table, epsilon=0.0):
        import torch
        self.net = net.eval()
        self.policy = self.net          # round_robin.network_counter hooks policy.value_head
        self.t = table
        self.epsilon = float(epsilon)
        self._torch = torch

    def orders(self, obs, rng=None):
        from assignment.qnet import q_values
        ms = MicroState(self.t, obs)
        while not ms.done():
            legal = ms.legal()
            if self.epsilon > 0 and (rng.random() if rng is not None else np.random.random()) < self.epsilon:
                a = _rng_choice(rng, np.flatnonzero(legal))
            else:
                q = q_values(self.net, [ms])[0]
                a = greedy_index(q, legal, rng)
            if not ms.apply(a):
                break
        return ms.env_action(ENV_ROWS)

    def act(self, env, obs, aid):
        return self.orders(obs[aid])
