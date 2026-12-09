"""Game slots with isolated random streams, played in lockstep (SPEC.md §6.1, §6.4).

The env shuffles each turn's orders with the GLOBAL python `random`, and env.reset(seed)
reseeds both global generators. So the assignment never passes a seed to the env
(reset() without a seed is deterministic: the start state is fixed per map) and each slot
owns its own `random` state (set before env.step, saved after) and its own numpy
Generators for the opponent and for greedy tie-breaks. A slot therefore plays the same
game whether it runs alone or next to other slots.
"""
import random

import numpy as np

from parallel_risk.env.parallel_risk_env import ParallelRiskEnv
from assignment.config import K, MAX_TURNS, ENV_ROWS, reward_config
from assignment.agents import SeqRandomAgent, HeuristicAgent

SEATS = ('agent_0', 'agent_1')


def make_opponent(kind, table, env):
    """An opponent object with orders(obs, rng) -> env action dict."""
    if kind == 'seq_random':
        return SeqRandomAgent(table)
    if kind == 'heuristic':
        return HeuristicAgent(table)
    if kind == 'masked_random':
        return _MaskedRandomOpp(env)
    if isinstance(kind, str) and kind.startswith('mix'):
        # 'mix' or 'mix:p': per episode, heuristic with probability p (default 0.5), else seq_random
        p = float(kind.split(':')[1]) if ':' in kind else 0.5
        return MixedOpponent(table, p)
    if isinstance(kind, str) and kind.startswith('pool:'):
        # 'pool:RUN/pool': the frozen snapshots saved by a self-play run (train_q --opponent pool)
        return SnapshotPool.from_dir(kind[5:]).opponent(table)
    if isinstance(kind, SnapshotPool):
        return kind.opponent(table)
    if hasattr(kind, 'orders'):
        return kind
    raise ValueError(f'unknown opponent {kind!r}')


class MixedOpponent:
    """A fixed mixture: each episode the opponent is the heuristic with probability p, else seq_random.

    The mixture is a fixed stochastic policy, so the learner still faces a stationary MDP."""

    def __init__(self, table, p=0.5):
        self.p = float(p)
        self.rand = SeqRandomAgent(table)
        self.heur = HeuristicAgent(table)
        self.current = self.rand

    def new_episode(self, rng):
        self.current = self.heur if rng.random() < self.p else self.rand

    def orders(self, obs, rng=None):
        return self.current.orders(obs, rng)


class SnapshotPool:
    """Frozen copies of the learner's Q-network, for self-play in the fictitious-play style.

    One pool is shared by every slot of a run. train_q adds a CPU copy of the online network every
    --pool-every transitions; each slot plays, per episode, one snapshot drawn uniformly from the pool
    (PoolOpponent). Once the pool stops growing it is a fixed stochastic policy, so the MDP the learner
    faces is stationary again at measurement time."""

    _cache = {}

    def __init__(self, model_cfg, epsilon=0.05):
        self.model_cfg = dict(model_cfg)
        self.epsilon = float(epsilon)
        self.nets = []
        self.added_at = []          # learner transitions at which each snapshot entered the pool

    def add(self, state_dict, transitions=0):
        from assignment.qnet import build_qnet
        net = build_qnet(self.model_cfg)
        net.load_state_dict({k: v.detach().cpu().clone() for k, v in state_dict.items()})
        for prm in net.parameters():
            prm.requires_grad_(False)
        self.nets.append(net.eval())
        self.added_at.append(int(transitions))
        return net

    def __len__(self):
        return len(self.nets)

    def opponent(self, table):
        return PoolOpponent(self, table)

    def save(self, path, k):
        """Write snapshot k as RUN/pool/snap_<k>.pt (Q-checkpoint format) and the pool's epsilon in pool.json."""
        import json
        import torch
        from pathlib import Path
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        sd = {n: v.detach().cpu() for n, v in self.nets[k].state_dict().items()}
        torch.save({'q_state_dict': sd, 'target_state_dict': sd, 'config': {'env': {}, 'model': self.model_cfg},
                    'transitions': self.added_at[k], 'updates': 0, 'learner_turns': 0, 'episodes': 0},
                   path / f'snap_{k:02d}.pt')
        (path / 'pool.json').write_text(json.dumps({'epsilon': self.epsilon, 'added_at': self.added_at}))

    @classmethod
    def from_dir(cls, path):
        """The pool a run saved in RUN/pool (snap_*.pt and pool.json), loaded once per process."""
        import json
        from pathlib import Path
        from assignment.qnet import load_qnet
        key = str(Path(path).resolve())
        if key not in cls._cache:
            files = sorted(Path(path).glob('snap_*.pt'))
            if not files:
                raise FileNotFoundError(f'no snap_*.pt in {path}')
            meta = Path(path) / 'pool.json'
            eps = json.loads(meta.read_text())['epsilon'] if meta.exists() else 0.05
            pool = None
            for f in files:
                net, ck = load_qnet(str(f))
                if pool is None:
                    pool = cls(net.model_config(), eps)
                pool.add(net.state_dict(), ck.get('transitions', 0))
            cls._cache[key] = pool
        return cls._cache[key]


class PoolOpponent:
    """One slot's view of a SnapshotPool: at each new episode it draws a snapshot uniformly with the
    slot's opponent stream and plays it as an epsilon-greedy QAgent from its own seat."""

    def __init__(self, pool, table):
        from assignment.agents import QAgent
        self.pool = pool
        self.t = table
        self._agent = QAgent
        self.k = None
        self.current = None

    def new_episode(self, rng):
        self.k = int(rng.integers(len(self.pool)))
        self.current = self._agent(self.pool.nets[self.k], self.t, epsilon=self.pool.epsilon)

    def orders(self, obs, rng=None):
        return self.current.orders(obs, rng)


def pool_orders(slots):
    """The env actions of the PoolOpponents of `slots` for this turn, with one forward per snapshot and
    micro-step instead of one per slot. Each slot draws from its own opponent stream in the same order as
    PoolOpponent.orders (epsilon draw, then a random action or a greedy tie-break), so the choices are the
    same; only the batching of the forwards differs."""
    from assignment.seqmdp import MicroState
    from assignment.qnet import q_values
    from assignment.agents import greedy_index
    micros = [MicroState(s.t, s.obs[s.oseat]) for s in slots]
    legal = [m.legal() for m in micros]
    active = [i for i, m in enumerate(micros) if not m.done()]
    while active:
        choice, need = {}, {}
        for i in active:
            opp, rng = slots[i].opp, slots[i].opp_rng
            if opp.pool.epsilon > 0 and rng.random() < opp.pool.epsilon:
                idx = np.flatnonzero(legal[i])
                choice[i] = int(idx[rng.integers(len(idx))])
            else:
                need.setdefault(opp.k, []).append(i)
        for k, idxs in need.items():
            qs = q_values(slots[idxs[0]].opp.pool.nets[k], [micros[i] for i in idxs])
            for i, q in zip(idxs, qs):
                choice[i] = greedy_index(q, legal[i], slots[i].opp_rng)
        still = []
        for i in active:
            if micros[i].apply(choice[i]) and not micros[i].done():
                legal[i] = micros[i].legal()
                still.append(i)
        active = still
    return [m.env_action(ENV_ROWS) for m in micros]


class _MaskedRandomOpp:
    """The research masked-random agent (K=5); it draws from the global np.random, so the slot swaps
    in its own numpy state around the call."""

    uses_global_np = True

    def __init__(self, env):
        from parallel_risk.agents.masked_random_agent import MaskedRandomAgentRLlib
        self.agent = MaskedRandomAgentRLlib.from_env(env, action_budget=K, max_troops=20)

    def orders(self, obs, rng=None):
        return self.agent.get_action_raw(obs)


class Slot:
    def __init__(self, map_id, table, opponent, seed, first_seat=0, shaping=True):
        self.map_id = map_id
        self.t = table
        self.env = ParallelRiskEnv(map_name=table.name, max_turns=MAX_TURNS, max_actions_per_turn=ENV_ROWS,
                                   reward_shaping_config=reward_config() if shaping else None)
        # The env must share the table's MapConfig identity only for speed; it keeps its own copy.
        self.opp = make_opponent(opponent, table, self.env)
        self.reseed(seed)
        self.episode = 0
        self.first_seat = first_seat
        self.obs = None
        self.reset()

    def reseed(self, seed):
        ss = np.random.SeedSequence(seed)
        a, b, c, d = ss.spawn(4)
        self.py_state = random.Random(int(a.generate_state(1)[0])).getstate()
        self.np_state = np.random.RandomState(int(b.generate_state(1)[0])).get_state()
        self.opp_rng = np.random.default_rng(c)
        self.tie_rng = np.random.default_rng(d)

    def reset(self):
        self.obs, _ = self.env.reset()
        if hasattr(self.opp, 'new_episode'):
            self.opp.new_episode(self.opp_rng)
        self.seat = SEATS[(self.first_seat + self.episode) % 2]
        self.oseat = SEATS[1 - SEATS.index(self.seat)]
        self.turn = 0
        self.ret = 0.0
        self.disc = 1.0
        self.rewards = []

    def restore(self, own_abs, troops, turn, seat):
        """Put the env in a saved turn-start state (absolute ownership 0/1, troops, turn number) with the
        learner in `seat`, and rebuild both observations (SPEC.md §9.3)."""
        env = self.env
        env.reset()
        gs = env.game_state
        gs['territory_ownership'][:] = np.asarray(own_abs, dtype=gs['territory_ownership'].dtype)
        gs['territory_troops'][:] = np.asarray(troops, dtype=gs['territory_troops'].dtype)
        gs['turn_number'] = int(turn)
        ownership = gs['territory_ownership'].tolist()
        for agent in env.agents:
            _, gs['available_income'][agent] = env._scan_regions(ownership, env._agent_index[agent])
        self.obs = {a: env._get_observation(a) for a in env.agents}
        self.seat = seat
        self.oseat = SEATS[1 - SEATS.index(seat)]
        self.turn = int(turn)
        self.rewards = []
        self.result = None

    def learner_obs(self):
        return self.obs[self.seat]

    def step(self, learner_action, opp_action=None):
        """Play one turn. Returns (reward for the learner, done, info of the learner).

        opp_action: the opponent's action when it was already chosen outside (pool_orders)."""
        opp = self.opp
        if opp_action is not None:
            pass
        elif getattr(opp, 'uses_global_np', False):
            saved = np.random.get_state()
            np.random.set_state(self.np_state)
            opp_action = opp.orders(self.obs[self.oseat])
            self.np_state = np.random.get_state()
            np.random.set_state(saved)
        else:
            opp_action = opp.orders(self.obs[self.oseat], self.opp_rng)
        saved_py = random.getstate()
        random.setstate(self.py_state)
        obs, rew, term, trunc, info = self.env.step({self.seat: learner_action, self.oseat: opp_action})
        self.py_state = random.getstate()
        random.setstate(saved_py)
        r = float(rew[self.seat])
        done = bool(term['__all__'] or trunc['__all__'])
        self.obs = obs
        self.turn += 1
        self.rewards.append(r)
        self.result = None
        if done:
            if term['__all__']:
                self.result = 1 if r > 0 else -1
            else:
                self.result = 0
        return r, done, info[self.seat]
