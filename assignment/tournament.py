"""Round robin with the assignment's agent types, without editing experiments/round_robin.py (SPEC.md §10.2).

    python -m assignment.tournament --spec assignment/results/tournament/spec_t2.json --maps ... \
        --games-per-map 10 --workers 12 --anchor masked_random --reference-agent masked_random \
        --output-dir assignment/runs/tournament/t2 --resume

New types: 'qnet' (a SeqQNet checkpoint, greedy, loaded with region padding to R=5),
'seq_random' and 'heuristic'. The patch below runs at import, so the spawned round-robin
workers, which re-import this module as __mp_main__, get it too.

Every agent, old types included, is also wrapped by `_Counted` for table T5: each outcome's
'a_stats' / 'b_stats' then carry the seat's orders, move orders, troops in move orders and
orders the env rejected. The wrapper only reads the action and the step's info; it changes
no decision and draws no random number, so it changes no game.
"""
import torch  # noqa: F401
import assignment.maps  # noqa: F401

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

import experiments.round_robin as rr

from assignment.config import K, R_PAD

NEW_TYPES = ('qnet', 'seq_random', 'heuristic')
CODE_FILES = ('agents.py', 'seqmdp.py', 'qnet.py', 'config.py', 'maps.py')


def code_sha256():
    root = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for name in CODE_FILES:
        h.update(name.encode())
        h.update((root / name).read_bytes())
    return h.hexdigest()


_CODE_SHA = code_sha256()


def order_stats(action):
    """Orders, move orders (source != dest) and troops in move orders of one submitted action dict."""
    n = int(action['num_actions'])
    rows = np.asarray(action['actions']).reshape(-1, 3)[:n]
    moves = rows[rows[:, 0] != rows[:, 1]]
    return {'orders': n, 'moves': int(len(moves)), 'move_troops': int(moves[:, 2].sum()) if len(moves) else 0}


def _hook_step(env):
    """Count each seat's orders in env.step, which play_game does not time (round_robin.py:488-497).

    After every step, env._assignment_stats[seat] holds that turn's orders, move orders, troops in
    move orders and rejected orders (the step's info 'invalid_actions', which play_game drops),
    plus turns = decisions = 1."""
    if '_assignment_stats' in env.__dict__:
        return
    env._assignment_stats = {}
    step = env.step

    def stepped(actions):
        out = step(actions)
        infos = out[4]
        env._assignment_stats = {aid: dict(order_stats(a), rejected=int(infos[aid]['invalid_actions']),
                                           turns=1, decisions=1)
                                 for aid, a in actions.items() if aid in infos}
        return out

    env.step = stepped


class _Counted:
    """The agent play_game sees. At each decision, `last_stats` holds the seat's PREVIOUS turn as
    counted by _hook_step; play_game sums it per seat into the outcome's 'a_stats' / 'b_stats'
    (round_robin.py:474-516). The game's last turn is never read, so every counter, and the
    'decisions' that round_robin's mean_stats_per_decision divides by, covers the same T-1 turns.
    The counting runs inside env.step, outside the window play_game times as decision time."""

    def __init__(self, act, agent):
        self._act = act
        self.agent = agent
        self.policy = getattr(agent, 'policy', None)    # what the forward counter hooks (round_robin.py:523-535)
        self.last_stats = None

    def act(self, env, obs, aid):
        _hook_step(env)
        self.last_stats = env._assignment_stats.get(aid)
        return self._act(env, obs, aid)


if 'qnet' not in rr.AGENT_TYPES:
    rr.AGENT_TYPES = tuple(rr.AGENT_TYPES) + NEW_TYPES
    rr.SPEC_KEYS['qnet'] = rr._COMMON_KEYS + rr._CHECKPOINT_KEYS + ('epsilon', 'code_sha256')
    rr.SPEC_KEYS['seq_random'] = rr._COMMON_KEYS + ('code_sha256',)
    rr.SPEC_KEYS['heuristic'] = rr._COMMON_KEYS + ('code_sha256',)
    _original_build = rr.build_contestant

    def build_contestant(agent_spec, map_name, action_budget, max_turns):
        """Cached (act, agent) as round_robin builds it, wrapped in a fresh _Counted per game."""
        act, agent = _build(agent_spec, map_name, action_budget, max_turns)
        counted = _Counted(act, agent)
        return counted.act, counted

    def _build(agent_spec, map_name, action_budget, max_turns):
        kind = agent_spec['type']
        if kind not in NEW_TYPES:
            return _original_build(agent_spec, map_name, action_budget, max_turns)
        key = (json.dumps(agent_spec, sort_keys=True), map_name, int(action_budget), int(max_turns))
        hit = rr._AGENT_CACHE.get(key)
        if hit is not None:
            return hit
        if agent_spec.get('code_sha256') not in (None, _CODE_SHA):
            raise ValueError(f"agent {agent_spec['name']!r}: code_sha256 differs from the code this worker imported")
        if int(action_budget) != K:
            raise ValueError(f'the sequential agents play K={K}, the spec plays K={action_budget}')
        from assignment.seqmdp import MapTable
        from assignment.agents import QAgent, SeqRandomAgent, HeuristicAgent
        table = MapTable(map_name, R_PAD)
        if kind == 'qnet':
            from assignment.qnet import load_qnet
            ckpt = torch.load(agent_spec['checkpoint'], map_location='cpu', weights_only=True)
            rr._require_budget(ckpt, action_budget, agent_spec)
            net, _ = load_qnet(agent_spec['checkpoint'], R=R_PAD)
            agent = QAgent(net, table, epsilon=float(agent_spec.get('epsilon', 0.0)))
        elif kind == 'seq_random':
            agent = SeqRandomAgent(table)
        else:
            agent = HeuristicAgent(table)

        def act(env_, obs, aid):
            return agent.orders(obs[aid])      # rng None: the global np.random, which play_game reseeds

        rr._AGENT_CACHE[key] = (act, agent)
        return act, agent

    rr.build_contestant = build_contestant


def precheck(spec_path):
    spec = json.loads(Path(spec_path).read_text(encoding='utf-8'))
    current = code_sha256()
    for a in spec['agents']:
        if a['type'] == 'qnet' and not Path(a['checkpoint']).exists():
            raise FileNotFoundError(f"agent {a['name']!r}: checkpoint not found: {a['checkpoint']}")
        if a['type'] in NEW_TYPES and a.get('code_sha256') not in (None, current):
            raise ValueError(f"agent {a['name']!r}: code_sha256 differs from the current assignment code; "
                             f"regenerate the spec (make_specs.py) or play with the code it pins")


if __name__ == '__main__':
    import argparse
    argv = sys.argv[1:]
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument('--spec')
    known, _ = pre.parse_known_args(argv)          # reads '--spec X' and '--spec=X' alike, as rr.main does
    if known.spec:
        precheck(known.spec)
    rr.main(argv)
