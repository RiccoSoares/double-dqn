"""Round-robin evaluation with Bradley-Terry ratings (roadmap 0.2).

Every agent in a spec plays every other agent on every map of a roster,
seats alternating, all at the same action budget K, and the outcomes are
fitted to a Bradley-Terry model (a draw counts as half a win for each side)
with bootstrap confidence intervals -- overall and per size bucket. This is
the yardstick that replaces "win rate vs MCTS-uniform(50)": a rating comes
from the whole table, so adding an agent never changes what the others mean.

Agent spec entries (JSON):
    {"name": "masked_random",    "type": "masked_random"}
    {"name": "mcts_uniform_200", "type": "mcts_uniform", "budget": 200}
    {"name": "mcts_gnn_b200",    "type": "mcts_gnn", "checkpoint": "x.pt",
                                 "budget": 200, "pw_sampler": "gnn", "use_value_fn": true}
    {"name": "mcts_gnn_b200_w2", "type": "mcts_gnn", "checkpoint": "x.pt", "budget": 200,
                                 "terminal_scale": 2, "value_perspective": "antisymmetric",
                                 "leaf_squash": "tanh"}
    {"name": "ppo_policy",       "type": "policy", "checkpoint": "y.pt", "deterministic": false}
    {"name": "ga_matched_400",   "type": "ga", "checkpoint": "y.pt", "preset": "matched_400"}
    {"name": "ga_k8_n3",         "type": "ga", "checkpoint": "y.pt", "population": 8,
                                 "generations": 3, "init": "gnn", "mirror": true}
A 'ga' agent is GAMoveSearchAgent (parallel_risk/agents/ga_move_search_agent.py):
'population' and 'generations' are required unless a 'preset' (a GA_PRESETS name)
supplies them, explicit keys override the preset, and 'init', 'mutation_rate',
'mirror' and 'elite_frac' are optional; values out of range are refused, and
results.json records the settings each GA agent resolved to ('ga_settings').
An 'mcts_gnn' agent that reads its value head (use_value_fn true, the default)
takes the search's scoring options (MCTSGNNAgent): 'value_perspective'
('agent_0' or 'antisymmetric'), 'terminal_scale' (W > 0: a decided game scores
+-W) and 'leaf_squash' ('none' or 'tanh'). An absent key keeps the default
('agent_0', 1.0, 'none'), the scoring of every run before 2026-11-03, so an
old spec replays unchanged; a value out of range, or the keys on any other
agent, is refused before a game is played; results.json records what each
such agent played with ('value_head_settings').
Every agent may carry a free-text 'note'. Any key its type does not read
(SPEC_KEYS), and a flag ('use_value_fn', 'deterministic', 'mirror') that is
not a JSON true or false, is refused before a game is played, so a misspelled
option cannot silently fall back to its default. Only the agents --only keeps
are checked.
A spec file holds {"action_budget": K, "max_turns": T, "agents": [...]}; see
experiments/reference_set_v1.json. Checkpoints must have been trained at
the spec's K (a match is always between equal-K agents, EXPERIMENT_LOG 7);
an optional "sha256" on an agent with a checkpoint pins the file, and a
mismatch stops the run before any game unless --allow-hash-mismatch is passed
(then it is a warning, kept in results.json's 'hash_warnings').

Every game is seeded from (base_seed, pair, map, game); the process playing
it builds both agents (or takes them from its cache) and only then reseeds
python, numpy and torch from that seed, so a game depends on nothing but its
seed and the two specs, whichever worker plays it and whatever that worker
built before, and a re-run replays the same games. (Until 2026-10-31 the
reseed came first, and a cache miss -- a network being constructed -- moved
torch's stream, so games of torch-sampling agents did not replay exactly.)

Ratings: natural-log Bradley-Terry strengths from the MM algorithm (Hunter
2004), reported in Elo units (400/ln 10 per nat) relative to --anchor (0 for
the anchor agent; mean 0 when no anchor is present). Only agents that games
link to the anchor (its connected component; without an anchor, the largest
one) are rated; any other agent -- one with no games, say -- gets NaN and a
warning. A virtual half win each way per pair keeps strengths finite when an
agent never loses. Confidence intervals are percentile bootstraps over games,
resampled within each (agent pair, map) cell, also when merged runs numbered
their pairs alike.

Outputs in --output-dir: results.json (the code that ran -- commit, branch,
uncommitted tracked changes -- spec, every game, pairwise tables, ratings),
ratings.csv, pairwise.csv, and five figures -- ratings.png
(ladder, overall and per bucket), pairwise.png (score heatmap),
rating_by_bucket.png (each agent's rating against map size),
rating_vs_compute.png (rating against seconds per decision) and
vs_<reference>_by_map.png (per-map score of every agent against
--reference-agent, Wilson 95%). Every finished game is appended to
outcomes.jsonl as it completes; --resume skips the games already there, so
a killed run continues, and --from-results rates the games of earlier
results files instead of playing (to combine staged runs). A game counts as
already there only if it was played with the same agent definitions,
checkpoints (SHA-256), K and max_turns (its fingerprint; an agent's 'note'
and 'sha256' pin are not part of it, so adding or correcting a pin replays
no game, and a terminal_scale counts as the float the search plays, so 2
and 2.0 are alike), and a game played again replaces its row, so
outcomes.jsonl keeps one row per game; rows from before fingerprints stop
a --resume unless --reuse-unfingerprinted reuses them (with a warning;
until 2026-11-04 they were reused by default), a last line cut short by a
crash is dropped, and a run refuses to start over a non-empty
outcomes.jsonl unless --resume or --overwrite says what to do with it.
sessions.json keeps each playing session's start, end, games played, wall
clock and code, brought up to date game by game, so results.json's
wall_clock_s adds up
every session of a resumed run, killed ones included ('agent_seconds' sums
both agents' decision time over the games); a --resume with nothing left to
play leaves every output as it was, and so does any run (a --from-results
merge rated again, say) whose results.json would differ from the one there
only in its timestamp and code, so relaunching a chain over committed outputs
does not modify them. Each outcome holds, per seat, the wall
seconds, decisions and process (CPU) seconds of the agent's decisions;
results.json and ratings.csv report per agent seconds per decision as total
seconds over total decisions (mean_s_per_decision, mean_cpu_s_per_decision)
and, as the tables before 2026-11 measured it, as the mean over games of
each game's ratio (game_mean_s_per_decision, game_mean_cpu_s_per_decision).
An agent that
reports per-decision search counters (a `last_stats` dict, as the GA does)
gets their sums over the game in its outcome ('a_stats' / 'b_stats', with
the decision count) and their means per decision in results.json
('mean_stats_per_decision'); outcomes without them rate as before. Every
agent's network calls are counted by a forward hook on its policy network
(`network_counter`; 0 without one): per seat in the outcome ('a_forwards',
'a_graphs') and per agent and decision in results.json
('mean_forwards_per_decision', 'mean_graphs_per_decision').

Usage:
    PYTHONPATH=. python experiments/round_robin.py \
        --spec experiments/reference_set_v1.json --games-per-map 30 \
        --workers 12 --output-dir experiments/round_robin_v1
    # a subset while iterating:
    ... --only masked_random,mcts_uniform_50,ppo_k10_mt100_final --maps simple_6,grid_20 --games-per-map 4
    # continue after a crash:
    ... --resume
    # second stage with fresh seeds, then rate both stages together:
    ... --base-seed 2000 --output-dir experiments/round_robin_v1_s2
    ... --from-results experiments/round_robin_v1/results.json experiments/round_robin_v1_s2/results.json \
        --output-dir experiments/round_robin_v1_all
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import numbers
import os
import sys
import time
import weakref
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.aggregate_seeds import BUCKETS, size_bucket  # one bucket definition for all tools

AGENT_TYPES = ('masked_random', 'mcts_uniform', 'mcts_gnn', 'policy', 'ga')
ELO_PER_NAT = 400.0 / math.log(10.0)  # one natural-log unit of strength = 173.7 Elo points
GA_KEYS = ('population', 'generations', 'init', 'mutation_rate', 'mirror', 'elite_frac')
GA_SPEC_KEYS = ('name', 'type', 'checkpoint', 'sha256', 'note', 'preset') + GA_KEYS
VALUE_HEAD_KEYS = ('value_perspective', 'terminal_scale', 'leaf_squash')   # MCTSGNNAgent's scoring options
# The keys build_contestant and checkpoint_hash_report read per agent type, plus a free-text 'note'.
# validate_spec refuses any other key, so a misspelled option fails instead of falling back to its default.
_COMMON_KEYS = ('name', 'type', 'note')
_CHECKPOINT_KEYS = ('checkpoint', 'sha256')
SPEC_KEYS = {
    'masked_random': _COMMON_KEYS,
    'mcts_uniform': _COMMON_KEYS + ('budget', 'uct_c'),
    'mcts_gnn': _COMMON_KEYS + _CHECKPOINT_KEYS + ('budget', 'c_puct', 'pw_sampler', 'use_value_fn',
                                                   'rollout_sampler') + VALUE_HEAD_KEYS,
    'policy': _COMMON_KEYS + _CHECKPOINT_KEYS + ('deterministic',),
    'ga': GA_SPEC_KEYS,
}
BOOL_KEYS = ('use_value_fn', 'deterministic')   # read with bool(), "false" is true (GA's 'mirror': _validate_ga)


# --------------------------------------------------------------------------- specs

def ga_settings(agent_spec: Dict) -> Dict:
    """GAMoveSearchAgent settings of a 'ga' spec: its preset, if any, overridden by its explicit keys."""
    from parallel_risk.agents.ga_move_search_agent import GA_PRESETS
    settings = {}
    if 'preset' in agent_spec:
        if agent_spec['preset'] not in GA_PRESETS:
            raise ValueError(f"agent {agent_spec['name']!r}: unknown GA preset {agent_spec['preset']!r}; "
                             f"one of {sorted(GA_PRESETS)}")
        settings.update(GA_PRESETS[agent_spec['preset']])
    settings.update({k: agent_spec[k] for k in GA_KEYS if k in agent_spec})
    return settings


def resolved_ga_settings(agent_spec: Dict) -> Dict:
    """Every GA_KEYS setting a 'ga' spec plays with: the constructor's defaults, then ga_settings."""
    import inspect
    from parallel_risk.agents.ga_move_search_agent import GAMoveSearchAgent
    params = inspect.signature(GAMoveSearchAgent.__init__).parameters
    merged = {k: params[k].default for k in GA_KEYS if params[k].default is not inspect.Parameter.empty}
    merged.update(ga_settings(agent_spec))
    return {k: merged[k] for k in GA_KEYS if k in merged}


def _validate_ga(agent_spec: Dict) -> None:
    """Refuse GA settings the agent would reject, or silently misread (its keys: `_validate_agent`)."""
    name = agent_spec['name']
    settings = ga_settings(agent_spec)
    for key in ('population', 'generations'):
        if key not in settings:
            raise ValueError(f"agent {name!r}: GA agents need a '{key}' (or a 'preset')")
        value = settings[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"agent {name!r}: GA '{key}' must be an integer >= 1, got {value!r}")
    for key, in_range, rule in (('elite_frac', lambda v: 0 < v <= 1, 'in (0, 1]'),
                                ('mutation_rate', lambda v: 0 <= v <= 1, 'in [0, 1]')):
        value = settings.get(key)
        if key in settings and (isinstance(value, bool) or not isinstance(value, numbers.Real) or not in_range(value)):
            raise ValueError(f"agent {name!r}: GA '{key}' must be a number {rule}, got {value!r}")
    if not isinstance(settings.get('mirror', False), bool):
        raise ValueError(f"agent {name!r}: GA 'mirror' must be true or false, got {settings['mirror']!r}")
    if settings.get('init', 'masked_random') not in ('masked_random', 'gnn'):
        raise ValueError(f"agent {name!r}: GA init must be 'masked_random' or 'gnn' "
                         f"('heuristic' is roadmap 1.5), got {settings['init']!r}")


def reads_value_head(agent_spec: Dict) -> bool:
    """True for an MCTS that scores its leaves with the network's value head (an 'mcts_gnn' without rollouts)."""
    return agent_spec['type'] == 'mcts_gnn' and bool(agent_spec.get('use_value_fn', True))


def value_head_settings(agent_spec: Dict) -> Dict:
    """The scoring options a value-head MCTS spec plays with: MCTSGNNAgent's defaults, then its explicit keys."""
    import inspect
    from parallel_risk.agents.mcts_gnn_agent import MCTSGNNAgent
    params = inspect.signature(MCTSGNNAgent.__init__).parameters
    settings = {k: agent_spec.get(k, params[k].default) for k in VALUE_HEAD_KEYS}
    settings['terminal_scale'] = float(settings['terminal_scale'])
    return settings


def _validate_value_head(agent_spec: Dict) -> None:
    """Refuse scoring options (VALUE_HEAD_KEYS) the search would reject, or would not read."""
    from parallel_risk.agents.mcts_agent import LEAF_SQUASHES, VALUE_PERSPECTIVES
    name = agent_spec['name']
    present = [k for k in VALUE_HEAD_KEYS if k in agent_spec]
    if not present:
        return
    if not reads_value_head(agent_spec):
        raise ValueError(f"agent {name!r}: {present} only apply to an 'mcts_gnn' agent that reads its "
                         f"value head (use_value_fn true)")
    for key, allowed in (('value_perspective', VALUE_PERSPECTIVES), ('leaf_squash', LEAF_SQUASHES)):
        if key in agent_spec and agent_spec[key] not in allowed:
            raise ValueError(f"agent {name!r}: '{key}' must be one of {allowed}, got {agent_spec[key]!r}")
    w = agent_spec.get('terminal_scale', 1.0)
    if isinstance(w, bool) or not isinstance(w, numbers.Real) or not (math.isfinite(w) and w > 0):
        raise ValueError(f"agent {name!r}: 'terminal_scale' must be a finite number > 0, got {w!r}")


def _validate_agent(agent_spec: Dict) -> None:
    """Refuse an agent entry the harness would reject or silently misread, before any game is played.

    Its type must be known and every key one its type reads (SPEC_KEYS); its
    flags must be JSON true or false, not strings; a pinned 'sha256' must be a
    hex digest. Then the checks of each type: an MCTS budget, the GA settings
    and the value-head scoring options.
    """
    name, kind = agent_spec['name'], agent_spec.get('type')
    if kind not in AGENT_TYPES:
        raise ValueError(f"agent {name!r}: type must be one of {AGENT_TYPES}, got {kind!r}")
    unknown = sorted(set(agent_spec) - set(SPEC_KEYS[kind]))
    if unknown:
        raise ValueError(f"agent {name!r}: unknown keys {unknown} for type {kind!r}; "
                         f"allowed: {list(SPEC_KEYS[kind])}")
    for key in BOOL_KEYS:
        if key in agent_spec and not isinstance(agent_spec[key], bool):
            raise ValueError(f"agent {name!r}: '{key}' must be true or false, got {agent_spec[key]!r}")
    pinned = agent_spec.get('sha256')
    if pinned is not None and not (isinstance(pinned, str) and len(pinned) == 64
                                   and set(pinned.lower()) <= set('0123456789abcdef')):
        raise ValueError(f"agent {name!r}: 'sha256' must be a SHA-256 hex digest (64 hex digits), got {pinned!r}")
    if kind in ('mcts_uniform', 'mcts_gnn') and 'budget' not in agent_spec:
        raise ValueError(f"agent {name!r}: MCTS agents need a 'budget'")
    if kind == 'ga':
        _validate_ga(agent_spec)
    _validate_value_head(agent_spec)


def validate_spec(spec: Dict, only: Optional[Sequence[str]] = None) -> None:
    """Refuse a spec the harness would reject or silently misread, before any game is played.

    The spec needs action_budget, max_turns and agents with unique, non-empty
    names. Each agent in `only` (every agent when None, the --only list
    otherwise) must pass `_validate_agent` and, if its type loads one, name a
    checkpoint that exists. Agents --only leaves out are not checked: they do
    not play, so a broken entry elsewhere in a shared spec does not stop a run.
    """
    for key in ('action_budget', 'max_turns', 'agents'):
        if key not in spec:
            raise ValueError(f"spec is missing '{key}'")
    names = [a.get('name') for a in spec['agents']]
    if len(set(names)) != len(names) or any(not n for n in names):
        raise ValueError(f'agent names must be unique and non-empty: {names}')
    for a in spec['agents']:
        if only is not None and a['name'] not in only:
            continue
        _validate_agent(a)
        if a['type'] in ('mcts_gnn', 'policy', 'ga'):
            if 'checkpoint' not in a:
                raise ValueError(f"agent {a['name']!r}: needs a 'checkpoint'")
            if not Path(a['checkpoint']).exists():
                raise FileNotFoundError(f"agent {a['name']!r}: checkpoint not found: {a['checkpoint']}")


def load_spec(path, only: Optional[Sequence[str]] = None) -> Dict:
    """The spec at `path`, checked by validate_spec (for the agents in `only`, when given)."""
    spec = json.loads(Path(path).read_text(encoding='utf-8'))
    validate_spec(spec, only)
    return spec


def sha256_of(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def checkpoint_hash_report(agents: Sequence[Dict]) -> Tuple[Dict[str, str], List[str]]:
    """Actual SHA-256 per checkpoint agent, and warnings where it differs from the pinned one."""
    hashes, warnings = {}, []
    for a in agents:
        if 'checkpoint' in a:
            hashes[a['name']] = sha256_of(a['checkpoint'])
            pinned = a.get('sha256')
            if pinned and pinned.lower() != hashes[a['name']]:
                warnings.append(f"{a['name']}: checkpoint SHA-256 {hashes[a['name']][:12]}... "
                                f"differs from the pinned {pinned[:12]}...")
    return hashes, warnings


def unique_maps() -> List[str]:
    """Registered maps minus aliases (same adjacency and regions as an earlier name), sorted by size."""
    from parallel_risk.env.map_config import MapRegistry
    seen, out = set(), []
    for name in MapRegistry.list_maps():
        cfg = MapRegistry.get(name)
        key = (cfg.n_territories, np.asarray(cfg.adjacency_matrix).tobytes(),
               json.dumps(cfg.regions, sort_keys=True, default=str))
        if key in seen:
            continue
        seen.add(key)
        out.append(name)
    out.sort(key=lambda m: (MapRegistry.get(m).n_territories, m))
    return out


# --------------------------------------------------------------------------- agents (built in the playing process)

_AGENT_CACHE: Dict = {}


def _infer_max_regions(state_dict) -> int:
    """Region padding width the policy was trained with, from its input projection."""
    return int(state_dict['input_proj.weight'].shape[1]) - 3


def _require_budget(checkpoint, action_budget: int, agent_spec: Dict) -> None:
    trained = int(checkpoint['config']['env'].get('action_budget', 5))
    if trained != action_budget:
        raise ValueError(f"agent {agent_spec['name']!r} was trained at K={trained} but the spec plays K={action_budget}; "
                         f"a match is only meaningful between equal-K agents")


def build_contestant(agent_spec: Dict, map_name: str, action_budget: int, max_turns: int):
    """(act, agent) for one spec on one map; act(env, obs, agent_id) -> action dict. Cached per process."""
    key = (json.dumps(agent_spec, sort_keys=True), map_name, int(action_budget), int(max_turns))
    hit = _AGENT_CACHE.get(key)
    if hit is not None:
        return hit
    from parallel_risk import ParallelRiskEnv
    env = ParallelRiskEnv(map_name=map_name, max_turns=max_turns,
                          max_actions_per_turn=max(10, action_budget), reward_shaping_config=None)
    kind = agent_spec['type']
    if kind == 'masked_random':
        from parallel_risk.agents.masked_random_agent import MaskedRandomAgentRLlib
        agent = MaskedRandomAgentRLlib(n_territories=env.map_config.n_territories,
                                       adjacency_matrix=env.map_config.adjacency_matrix,
                                       action_budget=action_budget, max_troops=20)

        def act(env_, obs, aid):
            return agent.get_action_raw(obs[aid])
    elif kind == 'mcts_uniform':
        from parallel_risk.agents.mcts_agent import MCTSAgent
        agent = MCTSAgent.from_env(env, simulation_budget=int(agent_spec['budget']),
                                   action_budget=action_budget,
                                   uct_c=float(agent_spec.get('uct_c', 1.41)))

        def act(env_, obs, aid):
            return agent.get_action(env_.game_state, aid)
    elif kind == 'mcts_gnn':
        import torch
        from parallel_risk.agents.mcts_gnn_agent import MCTSGNNAgent
        ckpt = torch.load(agent_spec['checkpoint'], map_location='cpu', weights_only=False)
        _require_budget(ckpt, action_budget, agent_spec)
        agent = MCTSGNNAgent.from_checkpoint(
            agent_spec['checkpoint'], env.map_config,
            simulation_budget=int(agent_spec['budget']), c_puct=float(agent_spec.get('c_puct', 1.4)),
            device='cpu', max_regions=_infer_max_regions(ckpt['policy_state_dict']),
            pw_sampler=agent_spec.get('pw_sampler', 'gnn'),
            use_value_fn=bool(agent_spec.get('use_value_fn', True)), max_turns=max_turns,
            rollout_sampler=agent_spec.get('rollout_sampler', 'widening'),
            **{k: agent_spec[k] for k in VALUE_HEAD_KEYS if k in agent_spec})

        def act(env_, obs, aid):
            return agent.get_action(env_.game_state, aid)
    elif kind == 'policy':
        import torch
        from parallel_risk.agents.gnn_agent import GNNAgent
        ckpt = torch.load(agent_spec['checkpoint'], map_location='cpu', weights_only=False)
        _require_budget(ckpt, action_budget, agent_spec)
        agent = GNNAgent.from_checkpoint(agent_spec['checkpoint'], env.map_config, device='cpu',
                                         deterministic=bool(agent_spec.get('deterministic', False)))

        def act(env_, obs, aid):
            return agent.get_action(obs[aid])
    elif kind == 'ga':
        import torch
        from parallel_risk.agents.ga_move_search_agent import GAMoveSearchAgent
        ckpt = torch.load(agent_spec['checkpoint'], map_location='cpu', weights_only=False)
        _require_budget(ckpt, action_budget, agent_spec)
        agent = GAMoveSearchAgent.from_checkpoint(
            agent_spec['checkpoint'], map_name, action_budget, max_turns=max_turns,
            max_regions=_infer_max_regions(ckpt['policy_state_dict']), device='cpu',
            **ga_settings(agent_spec))

        def act(env_, obs, aid):
            return agent.get_action(env_.game_state, aid)
    else:
        raise ValueError(f'unknown agent type {kind!r}')
    _AGENT_CACHE[key] = (act, agent)
    return act, agent


# --------------------------------------------------------------------------- games

def make_jobs(agents: Sequence[Dict], maps: Sequence[str], games_per_map: int, base_seed: int,
              action_budget: int, max_turns: int) -> List[Dict]:
    """One job per (unordered pair, map, game); seats alternate with the game index."""
    jobs = []
    for pi, (i, j) in enumerate(combinations(range(len(agents)), 2)):
        for mi, m in enumerate(maps):
            for g in range(games_per_map):
                jobs.append({
                    'pair': pi, 'a': agents[i], 'b': agents[j], 'map': m,
                    'seed': int(base_seed + pi * 1_000_000 + mi * 1_000 + g),
                    'a_seat': 'agent_0' if g % 2 == 0 else 'agent_1',
                    'action_budget': int(action_budget), 'max_turns': int(max_turns),
                })
    return jobs


def play_game(job: Dict) -> Dict:
    """One game; the result is from agent a's side (+1 win, 0 draw, -1 loss)."""
    import random
    import torch
    from parallel_risk import ParallelRiskEnv

    seed, K, T = int(job['seed']), int(job['action_budget']), int(job['max_turns'])
    # Seed after building: a cache miss constructs a network, which draws from torch's generator.
    act_a, agent_a = build_contestant(job['a'], job['map'], K, T)
    act_b, agent_b = build_contestant(job['b'], job['map'], K, T)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    env = ParallelRiskEnv(map_name=job['map'], max_turns=T, max_actions_per_turn=max(10, K),
                          reward_shaping_config=None)
    a_seat = job['a_seat']
    b_seat = 'agent_1' if a_seat == 'agent_0' else 'agent_0'
    acts = {a_seat: act_a, b_seat: act_b}
    agents = {a_seat: agent_a, b_seat: agent_b}
    seconds = {a_seat: 0.0, b_seat: 0.0}       # wall clock (perf_counter)
    cpu_seconds = {a_seat: 0.0, b_seat: 0.0}   # this process's CPU time (process_time)
    decisions = {a_seat: 0, b_seat: 0}
    counters = {a_seat: {}, b_seat: {}}   # per seat, sums of the agent's per-decision last_stats
    nets = {a_seat: network_counter(agent_a), b_seat: network_counter(agent_b)}
    forwards = {a_seat: 0, b_seat: 0}     # network calls of the seat's decisions, and graphs in them
    graphs = {a_seat: 0, b_seat: 0}

    obs, _ = env.reset(seed=seed)
    done, turns = False, 0
    rewards = {}
    while not done:
        actions = {}
        for aid in ('agent_0', 'agent_1'):
            if aid in obs:
                net = nets[aid]
                f0, g0 = (net.forwards, net.graphs) if net is not None else (0, 0)
                t0, c0 = time.perf_counter(), time.process_time()
                actions[aid] = acts[aid](env, obs, aid)
                seconds[aid] += time.perf_counter() - t0
                cpu_seconds[aid] += time.process_time() - c0
                decisions[aid] += 1
                if net is not None:
                    forwards[aid] += net.forwards - f0
                    graphs[aid] += net.graphs - g0
                _add_counters(counters[aid], getattr(agents[aid], 'last_stats', None))
        obs, rewards, terms, truncs, _ = env.step(actions)
        done = terms.get('__all__', False) or truncs.get('__all__', False)
        turns += 1
    ra, rb = float(rewards.get(a_seat, 0.0)), float(rewards.get(b_seat, 0.0))
    result = 1 if ra > rb else (-1 if rb > ra else 0)
    outcome = {
        'pair': job['pair'], 'a': job['a']['name'], 'b': job['b']['name'], 'map': job['map'],
        'seed': seed, 'a_seat': a_seat, 'result': result, 'turns': turns,
        'a_s_per_decision': seconds[a_seat] / max(1, decisions[a_seat]),
        'b_s_per_decision': seconds[b_seat] / max(1, decisions[b_seat]),
    }
    for side, seat in (('a', a_seat), ('b', b_seat)):   # the seat's totals (decision_times, network_per_decision)
        outcome.update({f'{side}_seconds': seconds[seat], f'{side}_decisions': decisions[seat],
                        f'{side}_cpu_seconds': cpu_seconds[seat], f'{side}_forwards': forwards[seat],
                        f'{side}_graphs': graphs[seat]})
    if 'fingerprint' in job:
        outcome['fingerprint'] = job['fingerprint']
    for side, seat in (('a', a_seat), ('b', b_seat)):
        if counters[seat]:
            outcome[f'{side}_stats'] = {'decisions': decisions[seat], **counters[seat]}
    return outcome


_FORWARD_COUNTERS = weakref.WeakKeyDictionary()   # policy network -> its ForwardCounter, in this process


def network_counter(agent):
    """The `ForwardCounter` on `agent`'s policy network, hooked on first use; None for an agent without one.

    Counting only: the hook changes no output, so it changes no game. It sees
    every forward of the network -- an MCTS+GNN agent's evaluator and policy
    sampler, the raw policy, the GA's value batches -- whoever runs it.
    """
    policy = getattr(agent, 'policy', None)
    if policy is None:
        return None
    counter = _FORWARD_COUNTERS.get(policy)
    if counter is None:
        from parallel_risk.models.gnn_gcn import ForwardCounter
        counter = _FORWARD_COUNTERS[policy] = ForwardCounter(policy)
    return counter


def _add_counters(totals: Dict, stats) -> None:
    """Add the numeric fields of one decision's `last_stats` dict to a seat's running sums."""
    if not isinstance(stats, dict):
        return
    for key, value in stats.items():
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            continue
        value = int(value) if isinstance(value, numbers.Integral) else float(value)
        totals[key] = totals.get(key, 0) + value


def _worker(job: Dict) -> Dict:
    import torch
    torch.set_num_threads(1)
    return play_game(job)


def outcome_key(o: Dict) -> Tuple:
    """What identifies a game independently of pair numbering: the two agents, map, seed and seat."""
    return (o['a'], o['b'], o['map'], int(o['seed']), o['a_seat'])


def job_key(job: Dict) -> Tuple:
    return (job['a']['name'], job['b']['name'], job['map'], int(job['seed']), job['a_seat'])


def pair_fingerprint(a: Dict, b: Dict, checkpoint_sha256: Dict[str, str], action_budget: int,
                     max_turns: int) -> str:
    """What the games of agents a and b are played with, as a short hash.

    SHA-256 of the two agent specs (sorted keys), their checkpoints' SHA-256
    and K and max_turns. It is part of a game's resume identity
    (`resume_key`), so --resume plays again the games of an agent redefined,
    retrained or given other rules under the same name. A spec counts as
    written, without its 'note' and its 'sha256' pin: the pin says what the
    checkpoint should be and the hash here is what it is, so adding or
    correcting a pin replays no game (a pin that does not match stops the run
    unless --allow-hash-mismatch). A terminal_scale the spec names counts as
    the float the search plays, so 2 and 2.0 are alike. Nothing else is
    normalized: an absent key and its default named, or budget 4 and 4.0,
    fingerprint apart and their games are played once more, while specs that
    play differently never fingerprint alike. A spec with neither a pin nor a
    terminal_scale fingerprints as it did when the pin still counted, so the
    rows written then are reused.
    """
    def spec(agent):
        settings = {k: v for k, v in agent.items() if k not in ('note', 'sha256')}
        if 'terminal_scale' in settings:   # validate_spec checked it is a number; the search stores float(it)
            settings['terminal_scale'] = float(settings['terminal_scale'])
        return settings
    blob = json.dumps({'a': spec(a), 'b': spec(b), 'a_sha256': checkpoint_sha256.get(a['name']),
                       'b_sha256': checkpoint_sha256.get(b['name']), 'action_budget': int(action_budget),
                       'max_turns': int(max_turns)}, sort_keys=True)
    return hashlib.sha256(blob.encode('utf-8')).hexdigest()[:16]


def resume_key(o: Dict) -> Tuple:
    """A game and what it was played with: outcome_key plus the fingerprint (None for rows from before 2026-11)."""
    return outcome_key(o), o.get('fingerprint')


def load_jsonl(path: Path) -> List[Dict]:
    """The rows of a JSONL file, [] if there is none.

    A malformed last line -- a write cut short by a crash -- is dropped with a
    warning (`trim_torn_tail` removes it from the file before rows are
    appended); a malformed earlier line raises ValueError.
    """
    if not path.exists():
        return []
    lines = [(number, line.strip()) for number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1)
             if line.strip()]
    out = []
    for k, (number, line) in enumerate(lines):
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError as e:
            if k < len(lines) - 1:
                raise ValueError(f'{path}, line {number}: not JSON ({e}); only a last line cut short '
                                 f'is dropped') from e
            print(f'WARNING: {path}, line {number}: dropping a last line cut short ({len(line)} characters)')
    return out


def trim_torn_tail(path: Path) -> None:
    """Cut a malformed last line off a JSONL file and end it with a newline, so appended rows get lines of their own."""
    if not path.exists():
        return
    text = path.read_text(encoding='utf-8')
    lines = text.splitlines(keepends=True)
    while lines and not lines[-1].strip():
        lines.pop()
    if lines:
        try:
            json.loads(lines[-1])
        except json.JSONDecodeError:
            lines.pop()
    clean = ''.join(lines)
    if clean and not clean.endswith('\n'):
        clean += '\n'
    if clean != text:
        path.write_text(clean, encoding='utf-8')


def drop_rows(path: Path, keys) -> None:
    """Rewrite a JSONL file of outcomes without the rows of these games (outcome_key), every other line as it is.

    The rows of games about to be played again go, so the file keeps one row
    per game, as played now, for --from-results and the next --resume. The
    new file replaces the old in one step, so a kill mid-write leaves the old.
    """
    lines = path.read_text(encoding='utf-8').splitlines(keepends=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(''.join(line for line in lines if line.strip() and outcome_key(json.loads(line)) not in keys),
                   encoding='utf-8')
    os.replace(tmp, path)


def merge_outcomes(*groups: Sequence[Dict]) -> List[Dict]:
    """Union of outcome lists, first occurrence of a game wins (keyed by outcome_key)."""
    seen, merged = set(), []
    for group in groups:
        for o in group:
            k = outcome_key(o)
            if k not in seen:
                seen.add(k)
                merged.append(o)
    return merged


def agent_seconds(outcomes: Sequence[Dict]) -> float:
    """Seconds both agents spent deciding, summed over every game: the compute the games took."""
    return float(sum(seat_time(o, 'a')[0] + seat_time(o, 'b')[0] for o in outcomes))


def rates_these_games(results_path: Path, outcomes: Sequence[Dict]) -> bool:
    """Whether results_path exists and rates exactly these games, as played (`resume_key`)."""
    try:
        previous = json.loads(results_path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return False
    return {resume_key(o) for o in previous.get('outcomes', [])} == {resume_key(o) for o in outcomes}


def holds_this_table(results_path: Path, payload: Dict) -> bool:
    """Whether results_path exists and equals `payload` apart from 'timestamp' and 'code'.

    Then writing it again (and its tables and figures) would change nothing but when and by
    which commit it was computed, e.g. a chain's merge rated again on relaunch.
    """
    try:
        previous = json.loads(results_path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return False
    volatile = ('timestamp', 'code')
    as_text = lambda d: json.dumps({k: v for k, v in d.items() if k not in volatile}, sort_keys=True, default=str)
    return as_text(previous) == as_text(json.loads(json.dumps(payload, default=str)))


def previous_sessions(out_dir: Path) -> List[Dict]:
    """The playing sessions of the earlier runs into out_dir, as its sessions.json records them.

    A directory written before sessions were recorded gets one entry instead,
    with its results.json's timestamp and wall clock: that run's last session
    only, the one record there is. No record at all gives [].
    """
    path = out_dir / 'sessions.json'
    if path.exists():
        try:
            return json.loads(path.read_text(encoding='utf-8'))
        except ValueError:
            print(f'WARNING: {path} is unreadable; earlier sessions go uncounted')
            return []
    try:
        previous = json.loads((out_dir / 'results.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return []
    if previous.get('sessions'):
        return previous['sessions']
    if previous.get('wall_clock_s'):
        return [{'start': None, 'end': previous.get('timestamp'), 'games_played': None,
                 'wall_clock_s': previous['wall_clock_s'], 'code': previous.get('code'),
                 'note': 'from a results.json written before sessions were recorded: its last session only'}]
    return []


def write_sessions(path: Path, sessions: Sequence[Dict]) -> None:
    """Replace path by the session list in one step, so a kill mid-write leaves the previous list."""
    tmp = path.with_name(path.name + '.tmp')
    try:
        tmp.write_text(json.dumps(sessions, indent=2), encoding='utf-8')
        os.replace(tmp, path)
    except OSError as e:   # bookkeeping must never stop the games
        print(f'WARNING: could not update {path}: {e}')


def play_all(jobs: Sequence[Dict], workers: int, progress: bool = True, sink=None) -> List[Dict]:
    """Play every job; largest maps first so the pool's tail is short.

    `sink(outcome)` is called as each game finishes (the caller appends it to
    outcomes.jsonl, so a crashed or killed run resumes where it stopped).
    """
    from parallel_risk.env.map_config import MapRegistry
    order = sorted(range(len(jobs)), key=lambda k: -MapRegistry.get(jobs[k]['map']).n_territories)
    outcomes: List[Optional[Dict]] = [None] * len(jobs)
    t0 = time.perf_counter()

    def record(k, outcome, n):
        outcomes[k] = outcome
        if sink is not None:
            sink(outcome)
        if progress and (n % 20 == 0 or n == len(order)):
            print(f'  {n}/{len(jobs)} games  ({time.perf_counter() - t0:.0f}s)', flush=True)

    if workers <= 1:
        import torch
        threads = torch.get_num_threads()
        # one torch thread, as in _worker: the thread count per game is then the same at any --workers.
        # Seconds per decision still depend on --workers, through the load on the machine's cores.
        torch.set_num_threads(1)
        try:
            for n, k in enumerate(order, 1):
                record(k, play_game(jobs[k]), n)
        finally:
            torch.set_num_threads(threads)
    else:
        import multiprocessing as mp
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
            futures = {pool.submit(_worker, jobs[k]): k for k in order}
            try:
                for n, fut in enumerate(as_completed(futures), 1):
                    record(futures[fut], fut.result(), n)
            except BaseException:
                pool.shutdown(wait=False, cancel_futures=True)   # stop at the error, not after every queued game
                raise
    return outcomes  # type: ignore[return-value]


# --------------------------------------------------------------------------- ratings

def tabulate(outcomes: Sequence[Dict], names: Sequence[str],
             maps: Optional[Sequence[str]] = None) -> Tuple[np.ndarray, np.ndarray]:
    """score[i, j] = wins of i over j plus half the draws; games[i, j] = games between i and j."""
    idx = {n: i for i, n in enumerate(names)}
    n = len(names)
    score = np.zeros((n, n))
    games = np.zeros((n, n))
    keep = None if maps is None else set(maps)
    for o in outcomes:
        if keep is not None and o['map'] not in keep:
            continue
        i, j = idx[o['a']], idx[o['b']]
        games[i, j] += 1
        games[j, i] += 1
        if o['result'] == 1:
            score[i, j] += 1
        elif o['result'] == -1:
            score[j, i] += 1
        else:
            score[i, j] += 0.5
            score[j, i] += 0.5
    return score, games


def fit_bradley_terry(score: np.ndarray, games: np.ndarray, prior: float = 0.5,
                      max_iter: int = 10_000, tol: float = 1e-10) -> np.ndarray:
    """Natural-log strengths, mean-centred, by the MM iteration p_i <- W_i / sum_j n_ij / (p_i + p_j).

    `prior` adds a virtual half win each way to every pair that played, so an
    agent that never lost (or never won) gets a finite strength.
    """
    n = score.shape[0]
    played = (games > 0).astype(float)
    np.fill_diagonal(played, 0.0)
    w = score + prior * played
    n_ij = games + 2 * prior * played
    W = w.sum(axis=1)
    p = np.ones(n)
    for _ in range(max_iter):
        denom = (n_ij / (p[:, None] + p[None, :])).sum(axis=1)
        p_new = np.where(denom > 0, W / np.where(denom > 0, denom, 1.0), p)
        p_new = p_new / np.exp(np.mean(np.log(p_new)))
        if np.max(np.abs(np.log(p_new) - np.log(p))) < tol:
            p = p_new
            break
        p = p_new
    return np.log(p) - np.mean(np.log(p))


def _rated_agents(games: np.ndarray, names: Sequence[str], anchor: Optional[str]) -> List[int]:
    """Indices of the agents a fit can rate: the anchor's connected component of the comparison graph.

    Agents are joined by the games they played against each other. Without
    the anchor among them (absent, or without games), the largest component
    is rated and mean-centred. Any other agent has no games linking it to
    those, so a rating of it would be an artifact of the fit.
    """
    played = games > 0
    seen, components = set(), []
    for start in range(len(names)):
        if start in seen or not played[start].any():
            continue
        component, stack = [], [start]
        seen.add(start)
        while stack:
            i = stack.pop()
            component.append(i)
            for j in np.flatnonzero(played[i]):
                if int(j) not in seen:
                    seen.add(int(j))
                    stack.append(int(j))
        components.append(sorted(component))
    if anchor in names:
        anchor_index = list(names).index(anchor)
        for component in components:
            if anchor_index in component:
                return component
    return max(components, key=len) if components else []


def _anchor(logs: np.ndarray, names: Sequence[str], anchor: Optional[str]) -> np.ndarray:
    if anchor in names:
        return logs - logs[list(names).index(anchor)]
    return logs - logs.mean()


def _anchored(rating: Dict, anchor: Optional[str]) -> bool:
    """Whether one `rate` result is relative to `anchor`, i.e. the anchor was rated (else mean 0)."""
    names = rating['names']
    return anchor in names and not math.isnan(rating['elo'][names.index(anchor)])


def wilson(score: float, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    centre = (score + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(score * (1 - score) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def rate(outcomes: Sequence[Dict], names: Sequence[str], anchor: Optional[str] = None,
         maps: Optional[Sequence[str]] = None, bootstrap: int = 500, seed: int = 0) -> Dict:
    """Elo-style ratings with percentile-bootstrap intervals (resampling games within each agent pair x map cell).

    A cell is keyed by the two agents' names, not by the run-local 'pair'
    index: in a --from-results merge those indices collide across runs.
    Only the anchor's connected component is fitted (`_rated_agents`); an
    agent outside it -- no games, or none linking it to the anchor -- gets a
    NaN rating and interval, with a warning.
    """
    score, games = tabulate(outcomes, names, maps)
    rated = _rated_agents(games, names, anchor)
    rated_names = [names[i] for i in rated]
    if len(rated) < len(names):
        print(f"WARNING: no games link {', '.join(n for n in names if n not in rated_names)} to "
              f"{anchor if anchor in rated_names else 'the rated agents'}"
              f"{'' if maps is None else f' on these {len(maps)} maps'}: rated NaN")
    sub = np.ix_(rated, rated)

    def fit(s: np.ndarray, g: np.ndarray) -> np.ndarray:
        """Elo of every agent: the rated agents' fit of the table, NaN for the rest."""
        out = np.full(len(names), np.nan)
        if rated:
            out[rated] = _anchor(fit_bradley_terry(s[sub], g[sub]), rated_names, anchor) * ELO_PER_NAT
        return out

    elo = fit(score, games)
    lo = hi = np.full(len(names), np.nan)
    if bootstrap > 0:
        keep = None if maps is None else set(maps)
        linked = set(rated_names)
        cells: Dict[Tuple, List[Dict]] = {}
        for o in outcomes:
            if (keep is None or o['map'] in keep) and o['a'] in linked and o['b'] in linked:
                cells.setdefault((tuple(sorted((o['a'], o['b']))), o['map']), []).append(o)
        rng = np.random.default_rng(seed)
        samples = np.empty((bootstrap, len(names)))
        for b in range(bootstrap):
            resampled = []
            for cell in cells.values():
                pick = rng.integers(0, len(cell), size=len(cell))
                resampled.extend(cell[k] for k in pick)
            s, g = tabulate(resampled, names, None)
            samples[b] = fit(s, g)
        lo = np.percentile(samples, 2.5, axis=0)
        hi = np.percentile(samples, 97.5, axis=0)
    return {
        'names': list(names),
        'elo': elo.tolist(), 'ci_lo': lo.tolist(), 'ci_hi': hi.tolist(),
        'games': games.sum(axis=1).tolist(),
        'score_matrix': score.tolist(), 'games_matrix': games.tolist(),
        'n_games': int(games.sum() / 2), 'maps': None if maps is None else list(maps),
    }


def rate_all(outcomes: Sequence[Dict], names: Sequence[str], maps: Sequence[str], sizes: Dict[str, int],
             anchor: Optional[str], bootstrap: int, seed: int = 0) -> Dict[str, Dict]:
    """'all' plus every size bucket that has maps."""
    out = {'all': rate(outcomes, names, anchor, None, bootstrap, seed)}
    for b in BUCKETS:
        bucket_maps = [m for m in maps if size_bucket(sizes[m]) == b]
        if bucket_maps:
            out[b] = rate(outcomes, names, anchor, bucket_maps, bootstrap, seed + 1)
    return out


def seat_time(o: Dict, side: str) -> Tuple[float, int, Optional[float]]:
    """(seconds, decisions, process seconds) of side 'a' or 'b' of one game.

    Outcomes recorded before 2026-11 carry only the game's seconds per
    decision: their decisions are the game's turns (an agent decides once a
    turn) and their process time is unknown (None).
    """
    if f'{side}_seconds' in o:
        return o[f'{side}_seconds'], o[f'{side}_decisions'], o.get(f'{side}_cpu_seconds')
    return o[f'{side}_s_per_decision'] * o['turns'], o['turns'], None


def decision_times(outcomes: Sequence[Dict], names: Sequence[str], clock: str = 'wall',
                   weighting: str = 'decision') -> Dict[str, float]:
    """Seconds per decision per agent over all its games (NaN for an agent without any).

    clock: 'wall' (time.perf_counter, inflated by whatever else loads the
        machine) or 'cpu' (time.process_time of the process playing the game;
        games recorded without it are left out).
    weighting: 'decision' -- total seconds over total decisions, so every
        decision weighs the same (the measure results.json and ratings.csv
        report as mean_s_per_decision); 'game' -- the mean over games of each
        game's seconds per decision, so a short game weighs as much as a long
        one (game_mean_s_per_decision: the measure reported until
        2026-11; seconds compare only between tables played at the same
        worker count and load).
    """
    total = {n: 0.0 for n in names}
    count = {n: 0 for n in names}   # decisions, or games
    for o in outcomes:
        for side in ('a', 'b'):
            seconds, decisions, cpu_seconds = seat_time(o, side)
            if clock == 'cpu':
                if cpu_seconds is None:
                    continue
                seconds = cpu_seconds
            if weighting == 'decision':
                total[o[side]] += seconds
                count[o[side]] += decisions
            else:
                total[o[side]] += o[f'{side}_s_per_decision'] if clock == 'wall' else seconds / max(1, decisions)
                count[o[side]] += 1
    return {n: (total[n] / count[n] if count[n] else float('nan')) for n in names}


def network_per_decision(outcomes: Sequence[Dict], names: Sequence[str], what: str = 'forwards') -> Dict[str, float]:
    """Network forwards (what='forwards') or graphs forwarded ('graphs') per decision, per agent.

    From the per-seat counts of `network_counter` ('a_forwards', 'a_graphs');
    0 for an agent without a network. Games recorded before 2026-11 carry no
    counts and are left out (NaN for an agent with no counted game).
    """
    total = {n: 0 for n in names}
    decisions = {n: 0 for n in names}
    for o in outcomes:
        for side in ('a', 'b'):
            if f'{side}_{what}' in o:
                total[o[side]] += o[f'{side}_{what}']
                decisions[o[side]] += o[f'{side}_decisions']
    return {n: (total[n] / decisions[n] if decisions[n] else float('nan')) for n in names}


def decision_stats(outcomes: Sequence[Dict], names: Sequence[str]) -> Dict[str, Dict[str, float]]:
    """Per agent, the mean per decision of each search counter its outcomes carry ('a_stats'/'b_stats').

    Each counter's mean is over the decisions of the games that carry it, so
    merging in games recorded before a counter existed does not dilute it;
    'decisions' counts the agent's decisions in all games with counters.
    Agents whose outcomes carry none (every agent without a `last_stats`,
    every game recorded before 2026-10-31) are left out.
    """
    sums: Dict[str, Dict[str, float]] = {}
    counted: Dict[str, Dict[str, int]] = {}   # per agent and counter, the decisions of the games carrying it
    for o in outcomes:
        for side in ('a', 'b'):
            stats = o.get(f'{side}_stats')
            if stats:
                agent_sums = sums.setdefault(o[side], {})
                agent_counted = counted.setdefault(o[side], {})
                for key, value in stats.items():
                    agent_sums[key] = agent_sums.get(key, 0) + value
                    agent_counted[key] = agent_counted.get(key, 0) + stats.get('decisions', 0)
    out = {}
    for name in names:
        s = sums.get(name)
        if s and s.get('decisions'):
            out[name] = {'decisions': s['decisions'],
                         **{k: v / counted[name][k] for k, v in s.items() if k != 'decisions' and counted[name][k]}}
    return out


def _pair_outcomes(outcomes: Sequence[Dict], a: str, b: str, map_name: Optional[str] = None):
    """Results from a's side for games between a and b (either ordering), optionally on one map."""
    out = []
    for o in outcomes:
        if map_name is not None and o['map'] != map_name:
            continue
        if o['a'] == a and o['b'] == b:
            out.append((o['result'], o['turns']))
        elif o['a'] == b and o['b'] == a:
            out.append((-o['result'], o['turns']))
    return out


def _score_stats(results) -> Dict:
    w = sum(r == 1 for r, _ in results)
    l = sum(r == -1 for r, _ in results)
    d = sum(r == 0 for r, _ in results)
    n = w + l + d
    s = (w + 0.5 * d) / n if n else float('nan')
    lo, hi = wilson(s, n) if n else (float('nan'), float('nan'))
    return {'games': n, 'wins_a': w, 'losses_a': l, 'draws': d, 'score_a': s,
            'draw_rate': d / n if n else float('nan'), 'wilson_lo': lo, 'wilson_hi': hi,
            'mean_turns': float(np.mean([t for _, t in results])) if n else float('nan')}


def pairwise_rows(outcomes: Sequence[Dict], names: Sequence[str]) -> List[Dict]:
    """Per unordered pair: games, a's wins/losses/draws, score with Wilson interval, draw rate, length."""
    rows = []
    for i, j in combinations(range(len(names)), 2):
        a, b = names[i], names[j]
        rows.append({'a': a, 'b': b, **_score_stats(_pair_outcomes(outcomes, a, b))})
    return rows


def score_by_map(outcomes: Sequence[Dict], a: str, b: str, maps: Sequence[str]) -> Dict[str, Dict]:
    """a's score over b on each map, with Wilson intervals."""
    return {m: _score_stats(_pair_outcomes(outcomes, a, b, m)) for m in maps}


# --------------------------------------------------------------------------- outputs

_SURFACE = '#fcfcfb'
_INK = '#0b0b0b'
_INK2 = '#52514e'
_MUTED = '#898781'
_GRID = '#e1e0d9'
_BASELINE = '#c3c2b7'
_SERIES = '#2a78d6'
_DIVERGING = ('#e34948', '#f0efec', '#2a78d6')  # row loses .. even .. row wins
# Categorical slots (reference palette); an agent's colour follows its position in the spec,
# so the same agent has the same colour in every figure and run.
_SLOTS = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#4a3aa7', '#e34948']


def agent_colors(names: Sequence[str]) -> Dict[str, str]:
    return {n: _SLOTS[i % len(_SLOTS)] for i, n in enumerate(names)}


def _chrome(ax):
    ax.set_facecolor(_SURFACE)
    ax.set_axisbelow(True)
    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)
    for spine in ('left', 'bottom'):
        ax.spines[spine].set_color(_BASELINE)
    ax.tick_params(colors=_MUTED, labelsize=9)


def plot_ratings(ratings: Dict[str, Dict], path: Path, anchor: Optional[str], subtitle: str):
    """One panel per group ('all' + buckets): agents on y (sorted by overall rating), Elo with 95% CI on x."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    groups = [g for g in ['all'] + list(BUCKETS) if g in ratings]
    names = ratings['all']['names']
    overall = ratings['all']['elo']
    # bottom = unrated (NaN), then weakest to strongest
    order = sorted(range(len(names)), key=lambda i: (not math.isnan(overall[i]), overall[i]))
    fig, axes = plt.subplots(1, len(groups), figsize=(3.4 * len(groups) + 1.2, 0.42 * len(names) + 1.8),
                             sharey=True, squeeze=False, facecolor=_SURFACE)
    ys = np.arange(len(names))
    for ax, g in zip(axes[0], groups):
        _chrome(ax)
        ax.xaxis.grid(True, color=_GRID, linewidth=0.8)
        r = ratings[g]
        elo = np.array(r['elo'])[order]
        lo = np.array(r['ci_lo'])[order]
        hi = np.array(r['ci_hi'])[order]
        has_ci = not np.isnan(lo).all()
        xerr = [elo - lo, hi - elo] if has_ci else None
        ax.errorbar(elo, ys, xerr=xerr, fmt='o', ms=7, color=_SERIES, mfc=_SERIES, mec=_SURFACE,
                    mew=1.2, elinewidth=1.5, capsize=0)
        ax.axvline(0, color=_BASELINE, lw=1)
        n_maps = len(r['maps']) if r['maps'] else 'all'
        ax.set_title(f"{g} · {r['n_games']} games · {n_maps} maps", color=_INK2, fontsize=10, loc='left')
        ax.set_xlabel('rating (Elo units)' + (f', {anchor} = 0' if _anchored(r, anchor) else ', mean = 0'),
                      color=_MUTED, fontsize=9)
    axes[0][0].set_yticks(ys)
    axes[0][0].set_yticklabels([names[i] for i in order], fontsize=9, color=_INK2)
    fig.suptitle(f'Bradley-Terry ratings, 95% bootstrap intervals · {subtitle}', color=_INK,
                 fontsize=12, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=150, facecolor=_SURFACE)
    plt.close(fig)


def plot_pairwise(rating: Dict, path: Path, subtitle: str):
    """Heatmap of row-beats-column scores (draws count half); cells carry the score and game count."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    names = rating['names']
    score = np.array(rating['score_matrix'])
    games = np.array(rating['games_matrix'])
    with np.errstate(invalid='ignore', divide='ignore'):
        frac = np.where(games > 0, score / np.where(games > 0, games, 1), np.nan)
    cmap = LinearSegmentedColormap.from_list('bt_diverging', list(_DIVERGING))
    cmap.set_bad(_SURFACE)
    n = len(names)
    fig, ax = plt.subplots(figsize=(max(7.0, 0.95 * n + 2.6), 0.75 * n + 2.2), facecolor=_SURFACE)
    im = ax.imshow(frac, cmap=cmap, vmin=0, vmax=1)
    for i in range(n):
        for j in range(n):
            if i == j or games[i, j] == 0:
                continue
            v = frac[i, j]
            ink = '#ffffff' if abs(v - 0.5) > 0.32 else _INK
            ax.text(j, i, f'{v:.2f}\n{int(games[i, j])} g', ha='center', va='center', fontsize=8, color=ink)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(names, rotation=35, ha='right', fontsize=9, color=_INK2)
    ax.set_yticklabels(names, fontsize=9, color=_INK2)
    ax.tick_params(colors=_MUTED, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(f'Row beats column: (wins + ½ draws) / games\n{subtitle}', color=_INK, fontsize=11, loc='left')
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cbar.ax.tick_params(colors=_MUTED, labelsize=8)
    cbar.outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=_SURFACE)
    plt.close(fig)


def plot_rating_by_bucket(ratings: Dict[str, Dict], path: Path, subtitle: str):
    """Rating of every agent per size bucket (separate fits), one line per agent: does the ordering
    change with map size? The research plan's x-axis."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    buckets = [b for b in BUCKETS if b in ratings]
    if len(buckets) < 2:
        return
    names = ratings['all']['names']
    colors = agent_colors(names)
    fig, ax = plt.subplots(figsize=(7.5, 0.35 * len(names) + 3.6), facecolor=_SURFACE)
    _chrome(ax)
    ax.yaxis.grid(True, color=_GRID, linewidth=0.8)
    x = np.arange(len(buckets))
    for i, name in enumerate(names):
        elo = np.array([ratings[b]['elo'][i] for b in buckets])
        lo = np.array([ratings[b]['ci_lo'][i] for b in buckets])
        hi = np.array([ratings[b]['ci_hi'][i] for b in buckets])
        off = (i - (len(names) - 1) / 2) * 0.04
        yerr = None if np.isnan(lo).any() else [elo - lo, hi - elo]
        ax.errorbar(x + off, elo, yerr=yerr, color=colors[name], lw=2, marker='o', ms=7,
                    mfc=colors[name], mec=_SURFACE, mew=1.2, elinewidth=1.2, capsize=0, label=name)
    ax.axhline(0, color=_BASELINE, lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{b}\n{len(ratings[b]['maps'])} maps · {ratings[b]['n_games']} games" for b in buckets],
                       fontsize=9, color=_INK2)
    ax.set_ylabel('rating (Elo units), per-bucket fit', color=_MUTED, fontsize=9)
    ax.legend(frameon=False, fontsize=9, labelcolor=_INK2, loc='upper left', bbox_to_anchor=(1.01, 1))
    ax.set_title(f'Rating by map size · {subtitle}', color=_INK, fontsize=12, loc='left')
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=_SURFACE)
    plt.close(fig)


def plot_rating_vs_compute(rating: Dict, times: Dict[str, float], path: Path, subtitle: str):
    """Rating against seconds per decision (log x): where each agent sits on the compute-strength frontier."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    names = rating['names']
    xs = np.array([max(times[n], 1e-5) for n in names])
    elo = np.array(rating['elo'])
    lo = np.array(rating['ci_lo'])
    hi = np.array(rating['ci_hi'])
    fig, ax = plt.subplots(figsize=(7.5, 5), facecolor=_SURFACE)
    _chrome(ax)
    ax.yaxis.grid(True, color=_GRID, linewidth=0.8)
    yerr = None if np.isnan(lo).all() else [elo - lo, hi - elo]   # an unrated agent's NaN draws nothing
    ax.errorbar(xs, elo, yerr=yerr, fmt='o', ms=8, color=_SERIES, mfc=_SERIES, mec=_SURFACE, mew=1.2,
                elinewidth=1.2, capsize=0)
    for x, y, n in zip(xs, elo, names):
        ax.annotate(n, (x, y), xytext=(7, 4), textcoords='offset points', fontsize=9, color=_INK2)
    ax.set_xscale('log')
    ax.axhline(0, color=_BASELINE, lw=1)
    ax.set_xlabel('mean seconds per decision (log scale)', color=_MUTED, fontsize=9)
    ax.set_ylabel('rating (Elo units)', color=_MUTED, fontsize=9)
    ax.set_title(f'Rating vs compute per decision · {subtitle}', color=_INK, fontsize=12, loc='left')
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=_SURFACE)
    plt.close(fig)


def plot_vs_reference_by_map(outcomes: Sequence[Dict], names: Sequence[str], reference: str,
                             maps: Sequence[str], sizes: Dict[str, int], path: Path, subtitle: str):
    """Every other agent's per-map score against `reference` (Wilson 95%), maps sorted by size."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    if reference not in names:
        return
    colors = agent_colors(names)
    others = [n for n in names if n != reference]
    fig, ax = plt.subplots(figsize=(max(9, 0.5 * len(maps) + 3), 5.2), facecolor=_SURFACE)
    _chrome(ax)
    ax.yaxis.grid(True, color=_GRID, linewidth=0.8)
    x = np.arange(len(maps))
    for i, name in enumerate(others):
        stats = score_by_map(outcomes, name, reference, maps)
        s = np.array([stats[m]['score_a'] for m in maps])
        lo = np.array([stats[m]['wilson_lo'] for m in maps])
        hi = np.array([stats[m]['wilson_hi'] for m in maps])
        off = (i - (len(others) - 1) / 2) * 0.09
        ax.errorbar(x + off, s, yerr=[s - lo, hi - s], color=colors[name], lw=1.6, marker='o', ms=6,
                    mfc=colors[name], mec=_SURFACE, mew=1.0, elinewidth=1.0, capsize=0, label=name)
    prev = None
    for xi, m in enumerate(maps):
        b = size_bucket(sizes[m])
        if prev is not None and b != prev:
            ax.axvline(xi - 0.5, color=_GRID, lw=1)
        prev = b
    ax.axhline(0.5, color=_BASELINE, lw=1)
    ax.set_ylim(-0.02, 1.02)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(['0', '25', '50', '75', '100%'])
    ax.set_xticks(x)
    ax.set_xticklabels([f'{m} ({sizes[m]})' for m in maps], rotation=25, ha='right', fontsize=8, color=_INK2)
    ax.set_ylabel(f'score vs {reference} (draws = ½)', color=_MUTED, fontsize=9)
    ax.legend(frameon=False, fontsize=9, labelcolor=_INK2, ncol=min(4, len(others)),
              loc='upper left', bbox_to_anchor=(0, -0.28))
    ax.set_title(f'Per-map score against {reference} · {subtitle}', color=_INK, fontsize=12, loc='left')
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=_SURFACE)
    plt.close(fig)


def write_csvs(ratings: Dict[str, Dict], pair_rows: Sequence[Dict], timing: Dict[str, Dict[str, float]],
               out_dir: Path):
    """ratings.csv (one row per group and agent, then one column per `timing` measure) and pairwise.csv."""
    with open(out_dir / 'ratings.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['group', 'agent', 'elo', 'ci95_lo', 'ci95_hi', 'games', *timing])
        for g, r in ratings.items():
            for i, name in enumerate(r['names']):
                w.writerow([g, name, f"{r['elo'][i]:.1f}", _fmt(r['ci_lo'][i]), _fmt(r['ci_hi'][i]),
                            int(r['games'][i]), *(f'{times[name]:.4f}' for times in timing.values())])
    with open(out_dir / 'pairwise.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['a', 'b', 'games', 'wins_a', 'losses_a', 'draws', 'score_a', 'wilson_lo', 'wilson_hi',
                    'draw_rate', 'mean_turns'])
        for r in pair_rows:
            w.writerow([r['a'], r['b'], r['games'], r['wins_a'], r['losses_a'], r['draws'],
                        f"{r['score_a']:.4f}", f"{r['wilson_lo']:.4f}", f"{r['wilson_hi']:.4f}",
                        f"{r['draw_rate']:.4f}", f"{r['mean_turns']:.1f}"])


def _fmt(v) -> str:
    return '' if v is None or (isinstance(v, float) and math.isnan(v)) else f'{v:.1f}'


def print_report(ratings: Dict[str, Dict], pair_rows: Sequence[Dict], times: Dict[str, float],
                 anchor: Optional[str]):
    r = ratings['all']
    order = sorted(range(len(r['names'])), key=lambda i: (math.isnan(r['elo'][i]), -r['elo'][i]))  # unrated last
    print(f"\nratings over all maps ({r['n_games']} games), Elo units"
          + (f', {anchor} = 0' if _anchored(r, anchor) else ', mean = 0'))
    for i in order:
        ci = f"  [{r['ci_lo'][i]:7.1f}, {r['ci_hi'][i]:7.1f}]" if not math.isnan(r['ci_lo'][i]) else ''
        print(f"  {r['names'][i]:26s} {r['elo'][i]:8.1f}{ci}   {int(r['games'][i]):4d} games   "
              f"{times[r['names'][i]] * 1000:8.1f} ms/decision")
    for g in BUCKETS:
        if g in ratings:
            rb = ratings[g]
            cells = ', '.join(f"{rb['names'][i]} {rb['elo'][i]:+.0f}" for i in order)
            print(f"  {g:16s} ({rb['n_games']} games): {cells}")
    print('\npairwise (score of a over b, draws = 1/2, Wilson 95%; draw rate; mean turns):')
    for p in pair_rows:
        print(f"  {p['a']:26s} vs {p['b']:26s} {p['score_a']:.3f} [{p['wilson_lo']:.2f}, {p['wilson_hi']:.2f}]"
              f"  W{p['wins_a']} L{p['losses_a']} D{p['draws']}  draws {p['draw_rate']:.0%}  {p['mean_turns']:.0f} turns")


# --------------------------------------------------------------------------- main

def main(argv=None):
    p = argparse.ArgumentParser(description='Round-robin evaluation with Bradley-Terry ratings')
    p.add_argument('--spec', required=True, help='JSON spec file (see experiments/reference_set_v1.json)')
    p.add_argument('--output-dir', required=True)
    p.add_argument('--maps', default=None, help='comma-separated; default = every registered map (aliases dropped)')
    p.add_argument('--only', default=None, help='comma-separated agent names to include')
    p.add_argument('--games-per-map', type=int, default=30, help='per pair; seats alternate')
    p.add_argument('--workers', type=int, default=12,
                   help='processes, one torch thread each; no game depends on it, seconds per decision do')
    p.add_argument('--base-seed', type=int, default=1000)
    p.add_argument('--bootstrap', type=int, default=500)
    p.add_argument('--anchor', default='masked_random', help='agent whose rating is 0 (mean 0 if absent)')
    p.add_argument('--reference-agent', default='mcts_uniform_200',
                   help='agent the per-map score figure is drawn against (skipped if absent)')
    p.add_argument('--resume', action='store_true',
                   help='skip games already in <output-dir>/outcomes.jsonl (a killed run continues); a game '
                        'recorded with other agent definitions, checkpoints, K or max_turns is played again '
                        'and its row replaced')
    p.add_argument('--overwrite', action='store_true',
                   help='discard the games in <output-dir>/outcomes.jsonl and play them all again (without '
                        '--resume or --overwrite, a non-empty outcomes.jsonl stops the run)')
    p.add_argument('--from-results', nargs='*', default=None,
                   help='rate the games recorded in these results.json files (plus outcomes.jsonl) '
                        'instead of playing; use it to combine staged runs')
    p.add_argument('--allow-hash-mismatch', action='store_true',
                   help="play although a checkpoint differs from the SHA-256 its spec pins (a warning, "
                        "recorded in results.json's hash_warnings); without it the run stops")
    p.add_argument('--reuse-unfingerprinted', action='store_true',
                   help='with --resume, reuse the games in outcomes.jsonl that carry no fingerprint (rows '
                        'recorded before 2026-11) on agent names, map, seed and seat alone; without it such '
                        'rows stop the run, since what they were played with cannot be told')
    p.add_argument('--no-plots', action='store_true')
    args = p.parse_args(argv)
    if args.resume and args.overwrite:
        p.error('--resume and --overwrite exclude each other')

    from parallel_risk.provenance import check_chain_code, code_provenance, warn_if_dirty
    check_chain_code('round_robin.py')   # started by a chain script: stop if the code changed since its launch
    from parallel_risk.env.map_config import MapRegistry

    code = code_provenance()
    warn_if_dirty(code)
    wanted = [n.strip() for n in args.only.split(',') if n.strip()] if args.only else None
    spec = load_spec(args.spec, wanted)   # only the agents that will play are checked
    agents = spec['agents']
    if wanted is not None:
        missing = [n for n in wanted if n not in {a['name'] for a in agents}]
        if missing:
            raise ValueError(f'--only names not in the spec: {missing}')
        agents = [a for a in agents if a['name'] in wanted]
    if len(agents) < 2:
        raise ValueError('need at least two agents')
    names = [a['name'] for a in agents]
    maps = ([m.strip() for m in args.maps.split(',') if m.strip()] if args.maps else unique_maps())
    sizes = {m: MapRegistry.get(m).n_territories for m in maps}
    K, T = int(spec['action_budget']), int(spec['max_turns'])
    hashes, hash_warnings = checkpoint_hash_report(agents)
    if hash_warnings and not args.allow_hash_mismatch:
        raise ValueError('checkpoints differ from the SHA-256 their spec pins (pass --allow-hash-mismatch '
                         'to play anyway): ' + '; '.join(hash_warnings))
    for w in hash_warnings:
        print(f'WARNING: {w}')

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / 'outcomes.jsonl'
    sessions_path = out_dir / 'sessions.json'

    jobs = make_jobs(agents, maps, args.games_per_map, args.base_seed, K, T)
    n_pairs = len(names) * (len(names) - 1) // 2
    sessions: List[Dict] = []   # the playing sessions behind the outcomes (none for --from-results)
    session_wall = 0.0
    if args.from_results is not None:
        # Rate only: games from the given results files plus this directory's outcomes.jsonl.
        groups = [json.loads(Path(f).read_text(encoding='utf-8'))['outcomes'] for f in args.from_results]
        outcomes = merge_outcomes(load_jsonl(jsonl_path), *groups)
        known = set(names)
        outcomes = [o for o in outcomes if o['a'] in known and o['b'] in known and o['map'] in sizes]
        print(f'{len(outcomes)} games from {len(args.from_results)} results file(s) and {jsonl_path.name}; '
              f'{len(names)} agents, {len(maps)} maps, K={K}, max_turns={T}')
    else:
        if not args.resume:
            if jsonl_path.exists() and jsonl_path.read_text(encoding='utf-8').strip() and not args.overwrite:
                p.error(f'{jsonl_path} holds the games of an earlier run: pass --resume to continue it, or '
                        f'--overwrite to discard them and play every game again')
            for stale in (jsonl_path, sessions_path):
                if stale.exists():
                    stale.unlink()
        fingerprints = {}
        for j in jobs:   # a game's resume identity includes what it is played with (pair_fingerprint)
            pair = (j['a']['name'], j['b']['name'])
            if pair not in fingerprints:
                fingerprints[pair] = pair_fingerprint(j['a'], j['b'], hashes, K, T)
            j['fingerprint'] = fingerprints[pair]
        recorded = {resume_key(o): o for o in load_jsonl(jsonl_path)} if args.resume else {}
        done, unfingerprinted = {}, 0
        for j in jobs:
            o = recorded.get((job_key(j), j['fingerprint']))
            if o is None and (job_key(j), None) in recorded:
                o, unfingerprinted = recorded[(job_key(j), None)], unfingerprinted + 1
            if o is not None:
                done[job_key(j)] = o
        pending = [j for j in jobs if job_key(j) not in done]
        recorded_games = {key for key, _ in recorded}
        redefined = sum(job_key(j) in recorded_games for j in pending)
        print(f'{len(names)} agents, {n_pairs} pairs, {len(maps)} maps, {args.games_per_map} games/map/pair '
              f'-> {len(jobs)} games at K={K}, max_turns={T}, {args.workers} workers'
              + (f'; {len(jobs) - len(pending)} already in {jsonl_path.name}, {len(pending)} to play' if args.resume else ''))
        if unfingerprinted and not args.reuse_unfingerprinted:
            p.error(f'{unfingerprinted} games in {jsonl_path} carry no fingerprint (recorded before 2026-11), so '
                    f'whether they were played with these agent definitions, checkpoints, K and max_turns cannot '
                    f'be told: pass --reuse-unfingerprinted to reuse them on agent names, map, seed and seat '
                    f'alone, or --overwrite to play every game again')
        if unfingerprinted:
            print(f'WARNING: {unfingerprinted} games in {jsonl_path.name} carry no fingerprint (recorded before '
                  f'2026-11): reused on agent names, map, seed and seat alone (--reuse-unfingerprinted)')
        if redefined:
            print(f'{redefined} games in {jsonl_path.name} were played with other agent definitions, checkpoints, '
                  f'K or max_turns under these names: they are played again and their rows replaced')
        if not pending and args.resume and rates_these_games(out_dir / 'results.json', [done[job_key(j)] for j in jobs]):
            print(f'nothing to play: {out_dir / "results.json"} already rates these {len(jobs)} games; every '
                  f'output is left as it was (--from-results rates them again)')
            return
        # Earlier sessions count only if their games are in this table (reused); otherwise it is all new.
        sessions = previous_sessions(out_dir) if args.resume and done else []
        played = []
        if pending:
            trim_torn_tail(jsonl_path)
            if redefined:   # their old rows go, or a later --from-results would rate them (first row wins)
                drop_rows(jsonl_path, {job_key(j) for j in pending})
            session = {'start': datetime.now().isoformat(), 'end': None, 'games_played': 0,
                       'wall_clock_s': 0.0, 'code': code}
            sessions.append(session)
            write_sessions(sessions_path, sessions)
            t0 = time.perf_counter()
            with open(jsonl_path, 'a', encoding='utf-8') as sink_file:
                def sink(outcome):
                    sink_file.write(json.dumps(outcome) + '\n')
                    sink_file.flush()
                    # Brought up to date game by game, so a killed session still counts on --resume.
                    session.update(end=datetime.now().isoformat(), games_played=session['games_played'] + 1,
                                   wall_clock_s=time.perf_counter() - t0)
                    write_sessions(sessions_path, sessions)
                played = play_all(pending, args.workers, sink=sink)
            session_wall = time.perf_counter() - t0
            session.update(end=datetime.now().isoformat(), wall_clock_s=session_wall)
            write_sessions(sessions_path, sessions)
        outcomes = [done[job_key(j)] if job_key(j) in done else None for j in jobs]
        by_key = {outcome_key(o): o for o in played}
        outcomes = [o if o is not None else by_key[job_key(j)] for o, j in zip(outcomes, jobs)]

    ratings = rate_all(outcomes, names, maps, sizes, args.anchor, args.bootstrap, seed=args.base_seed)
    pair_rows = pairwise_rows(outcomes, names)
    times = decision_times(outcomes, names)
    timing = {'mean_s_per_decision': times,   # every decision weighs the same; see decision_times
              'game_mean_s_per_decision': decision_times(outcomes, names, weighting='game'),
              'mean_cpu_s_per_decision': decision_times(outcomes, names, clock='cpu'),
              'game_mean_cpu_s_per_decision': decision_times(outcomes, names, clock='cpu', weighting='game')}
    search_stats = decision_stats(outcomes, names)
    network = {'mean_forwards_per_decision': network_per_decision(outcomes, names, 'forwards'),
               'mean_graphs_per_decision': network_per_decision(outcomes, names, 'graphs')}
    wall = float(sum(s['wall_clock_s'] for s in sessions if s.get('wall_clock_s') is not None))

    payload = {
        'timestamp': datetime.now().isoformat(),
        'code': code,
        'args': vars(args),
        'spec_file': str(args.spec),
        'spec': {k: v for k, v in spec.items() if k != 'agents'},
        'agents': agents,
        'ga_settings': {a['name']: resolved_ga_settings(a) for a in agents if a['type'] == 'ga'},
        'value_head_settings': {a['name']: value_head_settings(a) for a in agents if reads_value_head(a)},
        'checkpoint_sha256': hashes,
        'hash_warnings': hash_warnings,
        'maps': maps,
        'wall_clock_s': wall,                       # every playing session's, summed
        'sessions': sessions,
        'agent_seconds': agent_seconds(outcomes),   # both agents' decision time, summed over the games
        'n_games': len(outcomes),
        'ratings': ratings,
        'pairwise': pair_rows,
        **timing,
        'mean_stats_per_decision': search_stats,
        **network,
        'outcomes': outcomes,
    }
    unchanged = holds_this_table(out_dir / 'results.json', payload)
    if not unchanged:
        (out_dir / 'results.json').write_text(json.dumps(payload, indent=2, default=str), encoding='utf-8')
        write_csvs(ratings, pair_rows, timing, out_dir)
    subtitle = f'K={K}, {T} turns, {len(maps)} maps'
    if not args.no_plots and not unchanged:
        plot_ratings(ratings, out_dir / 'ratings.png', args.anchor, subtitle)
        plot_pairwise(ratings['all'], out_dir / 'pairwise.png', subtitle)
        plot_rating_by_bucket(ratings, out_dir / 'rating_by_bucket.png', subtitle)
        plot_rating_vs_compute(ratings['all'], times, out_dir / 'rating_vs_compute.png', subtitle)
        plot_vs_reference_by_map(outcomes, names, args.reference_agent, maps, sizes,
                                 out_dir / f'vs_{args.reference_agent}_by_map.png', subtitle)

    print_report(ratings, pair_rows, times, args.anchor)
    if search_stats:
        print('\nsearch counters, mean per decision:')
        for name, stats in search_stats.items():
            cells = ', '.join(f'{k} {v:.4g}' for k, v in stats.items() if k != 'decisions')
            print(f"  {name:26s} {cells}  ({stats['decisions']} decisions)")
    print('\nnetwork forwards per decision (graphs in them):')
    for name in names:
        print(f"  {name:26s} {network['mean_forwards_per_decision'][name]:10.4g} "
              f"({network['mean_graphs_per_decision'][name]:.4g})")
    over = f', {wall / 60:.1f} min over {len(sessions)} sessions' if len(sessions) > 1 else ''
    if unchanged:
        print(f'\n{len(outcomes)} games ({session_wall / 60:.1f} min played now{over}); {out_dir / "results.json"} '
              f'already holds this table (only its timestamp and code would change): every output is left as it was')
        return
    print(f'\n{len(outcomes)} games ({session_wall / 60:.1f} min played now{over}); wrote {out_dir / "results.json"}, '
          f'ratings.csv, pairwise.csv' + ('' if args.no_plots else ', ratings.png, pairwise.png, '
                                           'rating_by_bucket.png, rating_vs_compute.png, vs_<reference>_by_map.png'))


if __name__ == '__main__':
    main()
