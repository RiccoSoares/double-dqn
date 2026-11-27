"""Genetic move search on the policy's value head (Bauer 2024, Algorithm 1).

Roadmap item 1.2. Per decision, two populations of K-order moves coevolve,
one for the searching agent and one for its opponent. Every generation steps
every (own move, opponent move) pair one turn from the root with
RiskSimulator, scores the resulting states with one batched value-only
forward of the GCNPolicy, rates each move by its mean over the other
population, and evolves both populations (elitism, half-and-half crossover
over the orders, per-order mutation). The agent plays the best own move of
the last evaluated generation.

Reference: Bauer, "Artificial Intelligence With Graph Neural Networks Applied
to a Risk-Like Board Game", IEEE Trans. Games 16(2), 2024. Algorithm 1,
Sec. II-A and Table VI (and Sec. I-C for what a valid move is) are
authoritative. Details the paper leaves open come from his code
(github.com/andenrx/py-risk at 1f60434: risk/pygad.py, risk/rand.py,
risk/mcts_helper.py) and are marked 'py-risk'. Our own choices are marked
'ours'. Where the paper and py-risk conflict, the paper is followed and the
conflict is recorded (crossover: `GAMoveSearchAgent._child`). Where our valid
moves differ from Sec. I-C's (partial deployment among them),
`GAMoveSearchAgent._repair` says how and why.
"""

import math
import time

import numpy as np
import torch
from torch_geometric.data import Data

from parallel_risk.agents.masked_random_agent import MaskedRandomAgentRLlib
from parallel_risk.agents.mcts_agent import RiskSimulator, _key_to_action
from parallel_risk.agents.mcts_gnn_agent import GNNEvaluator
from parallel_risk.env.map_config import MapConfig, MapRegistry
from parallel_risk.models.action_decoder import ActionDecoder
from parallel_risk.models.gnn_gcn import GCNPolicy
from parallel_risk.training.torchrl.graph_wrapper import _LOG1P_100, _static_parts

# Bauer's Table VI settings (population, evaluated generations, mirror; the
# mutation rate, 25 % in all three, is the constructor default), and two
# settings for E2.2 matched on network evaluations (value_states). Nothing is
# evaluated twice in a decision, so a generation after the first adds only the
# k^2 - e^2 pairs that involve a child (e = k // 2 elites per side): k=4, n=8
# evaluates 16 + 7 * 12 = 100 states and k=10, n=5 evaluates 100 + 4 * 75 = 400,
# fewer when pairs end the game or reach a state already evaluated. These are
# nominal counts: match arms on the measured mean value_states per decision.
# The matched_* settings are ours, not Bauer's. Table VI uses k = 20-30 with
# n/k between 0.5 and 1; (4, 8) has n/k = 2. The paper never matches agents by
# network evaluations; it only reports that GG-net, Genetic Linear and both
# MCTS agents take approximately 30 s per move on Italy (p. 348).
GA_PRESETS = {
    'bauer_normal': dict(population=30, generations=25, mirror=True),
    'bauer_fast': dict(population=25, generations=25, mirror=False),
    'bauer_very_fast': dict(population=20, generations=10, mirror=False),
    'matched_100': dict(population=4, generations=8, mirror=False),
    'matched_400': dict(population=10, generations=5, mirror=False),
}

# Largest troop count of one order (ours): the agents' troop head has 20 bins
# with bin 0 masked (the env itself enforces no cap, and py-risk has none).
MAX_ORDER_TROOPS = 19
# Troop steps of the step mutation: py-risk's range, random_mutation_min_val /
# max_val = -4 / 4 (risk/pygad.py:160-161 at 1f60434); leaving out 0 is ours.
_TROOP_JITTER = (-4, -3, -2, -1, 1, 2, 3, 4)
# A non-terminal state scores NONTERMINAL_SCALE * tanh(V), strictly inside
# (-1, 1), so a conquest (+1 / -1) is always the extreme score. The bound is
# the paper's, the 0.995 margin py-risk's (risk/pygad.py:70 at 1f60434) and
# the tanh squash of our critic ours (see the class docstring).
NONTERMINAL_SCALE = 0.995


def canonical_key(rows) -> tuple:
    """The identity of a move, for deduplication and the pair cache (ours).

    Its orders stably sorted by source, the order RiskSimulator runs them in,
    with consecutive deploys to one territory merged into one: they run back
    to back and, after `GAMoveSearchAgent._repair`, each fits the income, so
    ((5, 5, 2), (5, 5, 3)) does exactly what ((5, 5, 5),) does. Transfers and
    attacks are not merged: each order fails on its own if it would take the
    last troop of the stack it meets, and an enemy attack on the source
    earlier in the turn can shrink that stack, so two orders can move troops
    where their sum moves none.
    """
    key = []
    for row in sorted(rows, key=lambda row: row[0]):
        if key and row[0] == row[1] and key[-1][0] == key[-1][1] == row[0]:
            key[-1] = (row[0], row[0], key[-1][2] + row[2])
        else:
            key.append(row)
    return tuple(key)


def batch_state_graphs(states, agent_idx, map_config: MapConfig, max_regions: int,
                       device='cpu') -> Data:
    """The graphs of many game states of one map, built in one vectorized pass.

    Args:
        states: game-state dicts (the env / RiskSimulator schema).
        agent_idx: index (0 or 1) of the agent each graph is seen from: one
            int for every state, or a sequence with one per state.
        map_config: the map all states are on.
        max_regions: region padding width of the network's input.

    Returns a batched Data whose x, edge_index, global_features and batch
    equal `GNNEvaluator._collate` over
    `env_to_graph(RiskSimulator.state_to_obs(state, agent), map_config,
    max_regions=max_regions)` per state (exactly; tests/test_ga_agent.py).
    Only the troop and ownership columns and the global features vary
    between states, so everything else comes from graph_wrapper's cached
    static parts and the per-state work is a few numpy operations.
    """
    static = _static_parts(map_config, max_regions)
    n = map_config.n_territories
    count = len(states)
    ownership = np.stack([s['territory_ownership'] for s in states])      # [B, n] owner index
    troops = np.stack([s['territory_troops'] for s in states])            # [B, n]
    viewer = np.broadcast_to(np.asarray(agent_idx), (count,))[:, None]
    mine = ownership == viewer                                            # [B, n]

    # Regions fully owned and the coming turn's income, as state_to_obs computes them.
    region_items = map_config.region_items
    region_control = np.zeros((count, len(region_items)), dtype=np.int8)
    income = np.array([s['income_per_turn'] for s in states], dtype=np.int64)
    for r, (_name, territories, bonus) in enumerate(region_items):
        owned = mine[:, list(territories)].all(axis=1)
        region_control[:, r] = owned
        income += bonus * owned

    # Same expressions and dtypes as env_to_graph, one row per state.
    x = np.empty((count, n, static.x_template.shape[1]), dtype=np.float32)
    x[:] = static.x_template
    x[:, :, 0] = np.log1p(troops) / _LOG1P_100
    x[:, :, 1] = np.where(mine, 1, -1)
    global_features = np.zeros((count, 2 + max_regions), dtype=np.float32)
    global_features[:, 0] = income.astype(np.float32) / 20.0
    global_features[:, 1] = np.array([s['turn_number'] for s in states],
                                     dtype=np.int32).astype(np.float32) / 100.0
    global_features[:, 2:2 + len(region_items)] = region_control

    offsets = torch.arange(count, dtype=torch.long) * n
    edge_index = (static.edge_index.unsqueeze(1) + offsets.view(1, -1, 1)).reshape(2, -1)
    data = Data(x=torch.from_numpy(x.reshape(count * n, -1)).to(device),
                edge_index=edge_index.to(device), num_nodes=count * n)
    data.global_features = torch.from_numpy(global_features).to(device)
    data.batch = torch.arange(count, dtype=torch.long).repeat_interleave(n).to(device)
    return data


class GAMoveSearchAgent:
    """Bauer's dual-population genetic move search, scored by a GCNPolicy's value head.

    Per decision (`get_action`):
      1. Initial populations of `population` moves for each side, unique by
         canonical key (at most 3k draws, so a population can end smaller),
         every move repaired (see `_repair`). This deduplication is ours.
         Algorithm 1 draws k moves per side, one sample(S, j) for each i in
         {1, 2, ..., k}, and py-risk keeps duplicates (risk/pygad.py:148-149
         at 1f60434).
      2. For each of `generations` evaluated generations (Algorithm 1's n,
         Table VI's iterations): step every (own, opponent) pair of moves
         one turn from the root and score the next state (below). P[i, j]
         is own's score, r_own[i] = mean_j P[i, j], r_opp[j] =
         mean_i -P[i, j]. Scores are cached for the decision: a pair seen in
         an earlier generation is not stepped again, and a next state that
         several pairs reach is forwarded once. Unless it was the last
         generation, both populations evolve (`_evolve`). Skipping the n-th
         evolve of Algorithm 1 is ours; it cannot change the move played,
         since that evolve keeps the best member.
      3. Play argmax r_own over the last evaluated own population (ties go
         to the lowest index, ours): exactly its orders, padded to
         max(10, K) rows.
    generations=1 is the sample-and-evaluate matrix without evolution.

    The cache is ours. Algorithm 1 re-evaluates every pair each iteration,
    and py-risk's step also randomises which player's orders go first. With
    the cache, bauer_normal / bauer_fast / bauer_very_fast forward at most
    34,200 / 12,169 / 3,100 states per decision instead of 45,000 / 15,625 /
    4,000. Compare with Table VI through bauer_states, and with MCTS through
    value_states. RiskSimulator.step draws no random numbers, so a cached
    pair's next state is the one a new step would reach, and its score the
    one a new forward would give (up to float rounding across batches).

    Scores. A pair whose step ends the game scores own's terminal reward
    exactly: +1 / -1 by conquest, 0 at the turn limit. Exact +-1 for a
    decided pair is py-risk's (risk/pygad.py:74 at 1f60434); Algorithm 1
    itself runs eval on every next state. 0 at the turn limit is ours: it is
    the result our env and round robin give a draw. It equals py-risk's tie
    value (0, i.e. probability 1/2: risk/pygad.py:21 and
    risk/mcts_helper.py:84, :170 at 1f60434), not a literal 'probability of
    winning', which would rank a draw with a loss. Our critic is not trained
    toward it: PPO bootstraps V(final observation) at the turn limit.

    Every other next state S' goes through one batched value-only forward
    and scores 0.995 * tanh(V_own(S')), or with mirror=True the mean of the
    two sides' views, 0.995 * (tanh(V_own(S')) - tanh(V_opp(S'))) / 2
    (Table VI's "mirror predictions": 'the model makes two predictions, one
    from each player's perspective, and averages them'; twice the forwards.
    Squashing each view before the average matches py-risk, whose network
    output is already bounded, risk/pygad.py:72 at 1f60434). Every
    non-terminal score is thus strictly inside (-1, 1), so a win is always
    the best outcome and a loss the worst. The bound is the paper's: its
    eval is a 'probability estimate of player 1 winning' (Algorithm 1) from
    a network whose tanh output lies in [-1, 1] (Sec. II-B, p. 346), and no
    such estimate can exceed a won game or fall below a lost one. The strict
    margin (0.995) and the exact +-1 for decided pairs are py-risk's
    (risk/pygad.py:70-74 at 1f60434). Squashing our critic with tanh is
    ours: the critic has no output bound, and tanh(V) is not a calibrated
    probability. The PPO value is a gamma = 0.99 discounted *shaped* return,
    about [-1, 0.8] in typical positions but beyond +-1 next to a conquest
    (seed-1 network: about 0.9 to 1.35 when the opponent is down to one
    territory, -1.1 to -1.3 when the searcher is). Raw values there make the
    GA turn down a win, give up its last territory rather than hold it, and
    model its opponent doing the same. The critic is also agent-relative
    and NOT antisymmetric: on medium maps V0 + V1 is about -0.2 to -0.4
    rather than 0, which mirror removes.

    Model of the turn. RiskSimulator resolves both sides' orders sorted by
    source, where the env shuffles them, so the search plans against the
    sorted order (ours: py-risk interleaves the two players' orders starting
    with a random player, risk/orders.py:167-194 at 1f60434; the paper
    ignores the ordering, fn. 4). Genes are orders, as in the paper
    (Sec. II-A): a move is a list of up to K (src, dst, troops) rows. The
    row list is ours, forced by our K-order action format. py-risk instead
    encodes a move as one army count per territory (its deploy slot) and
    per directed edge (risk/orders.py to_gene), so its crossover and
    mutation act on edge-aligned positions; ours act on a list of rows.
    Moves the simulator cannot tell apart share a canonical key
    (`canonical_key`, ours: the orders stably sorted by source, consecutive
    deploys to one territory merged), the key for deduplication and for the
    pair cache.

    Initial moves: 'masked_random' (the masked-random agent), 'gnn' (samples
    of the policy itself at the root, one forward per side through
    `GNNEvaluator`) or a callable (obs, k) -> list of action dicts, called
    once per side with that side's root observation. The paper specifies
    only 'randomly sampled moves' (Sec. II-A), drawn by sample(S, j), a
    'method for sampling valid moves for player j' (Algorithm 1).
    Masked-random followed by `_repair` satisfies that, with validity as our
    env defines it (see `_repair`). py-risk's code samples with rand_move
    (risk/rand.py), a frontier heuristic: roadmap item 1.5 ('heuristic',
    not built yet). 'gnn' (samples of our policy) is ours.

    Randomness comes only from the global np.random stream (operators,
    masked-random) and the global torch generator (policy samples), which
    round_robin.play_game reseeds per game: the agent keeps no generator of
    its own, because the round robin caches agents across games.

    After each decision, `last_stats` holds its accounting (roadmap 1.4):
      value_states    graphs through the value forward: every distinct
                      non-terminal next state of the decision once,
                      x (1 + mirror)
      policy_states   graphs through a policy forward (2 with init='gnn')
      forward_calls   batched network calls, value and policy
      sim_steps       RiskSimulator.step calls (pairs not seen before)
      pair_evals      pairs scored: population sizes multiplied, summed
                      over generations, caching ignored (k^2 * n when the
                      populations are full)
      terminal_pairs  stepped pairs whose step ended the game
      bauer_states    pair_evals x (1 + mirror): network evaluations with
                      no reuse across generations, the quantity whose
                      ratios reproduce Table VI's speedup row exactly
                      (1.00x / 2.88x / 11.25x for the bauer_* presets;
                      45,000 / 15,625 / 4,000 are our arithmetic, the
                      paper reports only ratios)
      seconds, cpu_seconds   wall clock (perf_counter) and process time
    and `last_generations` one dict per evaluated generation with the
    populations as order tuples ('own', 'opp'), 'P', 'r_own' and 'r_opp'.
    """

    def __init__(self, policy, map_config: MapConfig, action_budget: int,
                 population: int, generations: int, mutation_rate: float = 0.25,
                 mirror: bool = False, init='masked_random', elite_frac: float = 0.5,
                 max_turns: int = 100, device='cpu', max_batch: int = 4096):
        """
        Args:
            policy: a GCNPolicy; only its value head is used, except for
                init='gnn'. Put in eval mode here.
            map_config: the map the agent plays.
            action_budget: K, the most orders a move holds.
            population: k, moves per population.
            generations: evaluated generations, >= 1.
            mutation_rate: probability that each order of a child mutates
                (Table VI: 25 %; per order because the paper's genes are
                orders, see `_child`).
            mirror: score pairs from both sides' value (see the class docstring).
            init: 'masked_random', 'gnn' or a callable (obs, k) -> list of
                action dicts.
            elite_frac: fraction of each population kept as parents
                (rounded down, at least one; py-risk's pop_size // 2 at the
                default 0.5, see `_evolve`).
            max_turns: the game's turn limit (the simulator must match the env).
            device: torch device of the policy.
            max_batch: most graphs per value forward.
        """
        if isinstance(init, str) and init == 'heuristic':
            raise NotImplementedError(
                "init='heuristic' is py-risk's frontier sampler (rand_move, from his code, not the paper), "
                "roadmap item 1.5, which is not built yet; use 'masked_random', 'gnn' or a callable "
                "(obs, k) -> moves")
        if not (callable(init) or init in ('masked_random', 'gnn')):
            raise ValueError(f"init must be 'masked_random', 'gnn' or a callable, got {init!r}")
        if int(population) < 1 or int(generations) < 1:
            raise ValueError(f'population and generations must be >= 1, got {population}, {generations}')
        if not 0.0 < elite_frac <= 1.0:
            raise ValueError(f'elite_frac must be in (0, 1], got {elite_frac}')
        if not 0.0 <= mutation_rate <= 1.0:
            raise ValueError(f'mutation_rate must be in [0, 1], got {mutation_rate}')

        self.policy = policy
        self.map_config = map_config
        self.action_budget = int(action_budget)
        self.population = int(population)
        self.generations = int(generations)
        self.mutation_rate = float(mutation_rate)
        self.mirror = bool(mirror)
        self.init = init
        self.elite_frac = float(elite_frac)
        self.max_turns = int(max_turns)
        self.device = torch.device(device) if isinstance(device, str) else device
        self.max_batch = int(max_batch)
        self.max_actions_per_turn = max(10, self.action_budget)
        # Region padding width the network was built for (input projection = 3 + max_regions).
        self.max_regions = int(policy.node_features_dim) - 3
        if self.max_regions < len(map_config.regions):
            raise ValueError(f'the policy takes {self.max_regions} region features but the map has '
                             f'{len(map_config.regions)} regions')
        policy.eval()

        self.sim = RiskSimulator(map_config, max_turns=self.max_turns)
        n = map_config.n_territories
        self._move_sampler = MaskedRandomAgentRLlib(
            n, map_config.adjacency_matrix, action_budget=self.action_budget, max_troops=20)
        # One fresh order per call: the replacement mutation.
        self._order_sampler = MaskedRandomAgentRLlib(
            n, map_config.adjacency_matrix, action_budget=1, max_troops=20)
        self._evaluator = None
        if init == 'gnn':
            if int(policy.action_budget) != self.action_budget:
                raise ValueError(f'init=gnn needs a policy with K={self.action_budget} heads, '
                                 f'got {policy.action_budget}')
            # cand_batch=k: one draw from the root forward's slot tables gives a whole population.
            self._evaluator = GNNEvaluator(
                policy, ActionDecoder(action_budget=self.action_budget, max_troops=20),
                map_config, self.sim, self.action_budget, self.device,
                max_regions=self.max_regions, cand_batch=self.population)

        self.last_stats = {}
        self.last_generations = []
        # Per-decision registry of the distinct moves seen (canonical key -> id).
        self._ids = {}
        self._rows = []
        self._actions = []

    @classmethod
    def from_checkpoint(cls, path, map_name: str, action_budget: int, max_turns: int = 100,
                        max_regions: int = None, device='cpu', **ga_kwargs) -> 'GAMoveSearchAgent':
        """Load a GCNPolicy checkpoint and wrap it in a GA agent for `map_name`.

        The feature widths come from the saved weights, as in
        `GNNAgent.from_checkpoint` (a multi-map checkpoint pads region
        features to its roster's largest region count). `max_regions`, when
        given (round_robin passes the width it inferred), must agree with
        them. The checkpoint must have been trained at `action_budget`.
        `ga_kwargs` go to the constructor (population, generations, ...).
        """
        torch_device = torch.device(device)
        checkpoint = torch.load(path, map_location=torch_device, weights_only=False)
        config = checkpoint['config']
        state_dict = checkpoint['policy_state_dict']
        trained_budget = int(config['env'].get('action_budget', 5))
        if trained_budget != int(action_budget):
            raise ValueError(f'{path} was trained at K={trained_budget}, not K={action_budget}')
        node_features_dim = int(state_dict['input_proj.weight'].shape[1])    # 3 + max_regions
        global_features_dim = int(state_dict['global_proj.weight'].shape[1])  # 2 + max_regions
        if max_regions is not None and int(max_regions) != node_features_dim - 3:
            raise ValueError(f'max_regions={max_regions} does not match the weights '
                             f'({node_features_dim - 3})')
        policy = GCNPolicy(
            node_features_dim=node_features_dim,
            global_features_dim=global_features_dim,
            hidden_dim=config['model'].get('hidden_dim', 128),
            num_layers=config['model'].get('num_layers', 3),
            action_budget=trained_budget,
            max_troops=20,
            dropout=config['model'].get('dropout', 0.1),
        )
        policy.load_state_dict(state_dict)
        policy.to(torch_device)
        policy.eval()
        return cls(policy, MapRegistry.get(map_name), trained_budget, max_turns=max_turns,
                   device=torch_device, **ga_kwargs)

    # ------------------------------------------------------------------ decision

    def get_action(self, game_state: dict, agent_id: str) -> dict:
        """Run the GA from `game_state` and return agent_id's move.

        Args:
            game_state: the env's game_state dict (RiskSimulator schema).
            agent_id: 'agent_0' or 'agent_1'.

        Returns:
            {'num_actions': int, 'actions': int32 array [max(10, K), 3]}.
        """
        wall0, cpu0 = time.perf_counter(), time.process_time()
        own = agent_id
        opp = 'agent_1' if agent_id == 'agent_0' else 'agent_0'
        root = RiskSimulator.clone_state(game_state)
        views = {side: self._side_view(root, side) for side in (own, opp)}
        self._ids, self._rows, self._actions = {}, [], []
        stats = {'value_states': 0, 'policy_states': 0, 'forward_calls': 0, 'sim_steps': 0,
                 'pair_evals': 0, 'terminal_pairs': 0}

        if self._evaluator is not None:
            self._evaluator.new_search()
        pops = {side: self._initial_population(root, side, views[side]) for side in (own, opp)}
        if self._evaluator is not None:
            stats['policy_states'] += self._evaluator.n_graphs
            stats['forward_calls'] += self._evaluator.n_forwards

        cache = {}          # (own move id, opponent move id) -> P
        state_scores = {}   # next state already forwarded -> its score
        generations = []
        for g in range(self.generations):
            payoff = self._evaluate(root, own, opp, pops[own], pops[opp], cache, state_scores, stats)
            r_own = payoff.mean(axis=1)
            r_opp = (-payoff).mean(axis=0)
            generations.append({'own': [self._rows[m] for m in pops[own]],
                                'opp': [self._rows[m] for m in pops[opp]],
                                'P': payoff, 'r_own': r_own, 'r_opp': r_opp})
            if g + 1 < self.generations:
                pops[own] = self._evolve(pops[own], r_own, views[own])
                pops[opp] = self._evolve(pops[opp], r_opp, views[opp])

        best = int(np.argmax(r_own))   # first maximum: ties go to the lowest index
        action = _key_to_action(self._rows[pops[own][best]], self.max_actions_per_turn)
        self.last_generations = generations
        self.last_stats = {**stats, 'bauer_states': stats['pair_evals'] * (1 + self.mirror),
                           'seconds': time.perf_counter() - wall0,
                           'cpu_seconds': time.process_time() - cpu0}
        return action

    def _side_view(self, root: dict, side: str) -> dict:
        """What the samplers and the repair need about one side at the root."""
        obs = self.sim.state_to_obs(root, side)
        return {'obs': obs,
                'owned': (obs['territory_ownership'] == 1).tolist(),
                'troops': obs['territory_troops'].tolist(),
                'income': int(obs['available_income'][0])}

    def _register(self, rows: tuple) -> int:
        """Id of a repaired move, by its canonical key (`canonical_key`)."""
        key = canonical_key(rows)
        move_id = self._ids.get(key)
        if move_id is None:
            move_id = self._ids[key] = len(self._rows)
            self._rows.append(rows)
            self._actions.append(_key_to_action(rows, self.max_actions_per_turn))
        return move_id

    def _initial_population(self, root: dict, side: str, view: dict) -> list:
        """Up to k distinct repaired moves for `side` (at most 3k sampler draws; deduplicating is ours)."""
        k = self.population
        if callable(self.init):
            supplied = [_action_rows(move) for move in self.init(view['obs'], k)]
        ids, members = [], set()
        draws = 0
        while len(ids) < k:
            if callable(self.init):
                if draws >= len(supplied):
                    break
                rows = supplied[draws]
            elif draws >= 3 * k:
                break
            elif self.init == 'masked_random':
                rows = [tuple(int(v) for v in order) for order in self._move_sampler.get_action(view['obs'])]
            else:   # 'gnn': the policy's own samples at the root, k per draw from one forward's slot tables
                rows = [tuple(order) for order in self._evaluator.propose_action(root, side).tolist()]
            draws += 1
            move_id = self._register(self._repair(rows, view))
            if move_id not in members:
                members.add(move_id)
                ids.append(move_id)
        if not ids:
            raise ValueError(f'the init callable returned no moves for {side}')
        return ids

    def _repair(self, rows, view: dict) -> tuple:
        """A move made valid at the root under the turn-start masks.

        In row order: drop orders whose source the side does not own or
        whose destination is neither the source (deploy) nor adjacent;
        clip troops to [1, MAX_ORDER_TROOPS]; trim deploys so their sum stays
        within the coming turn's income, and each source's outgoing orders
        so their sum leaves one troop behind on its pre-turn stack (the
        decoder's own rule); drop orders trimmed to zero. Keeps the first K
        orders that survive. This also removes the no-op orders (1-troop
        sources, spent income) that masked-random and the policy emit.

        Validity here is our env's and our action space's: at most K orders,
        troops capped at 19 by the agents' 20-bin troop head, and one troop
        left behind by every transfer or attack (the env rejects the rest,
        validators.py:125-143). Two rules are ours: outgoing troops are
        bounded by the pre-turn stack, because the env shuffles orders, and a
        move may deploy less than its income. The paper's valid moves
        (Sec. I-C, fn. 6) deploy the whole income, may attack and transfer
        with the armies present after deployment, and may move every army.
        py-risk's repair (on_mutation, risk/pygad.py:97-136 at 1f60434)
        enforces full deployment and post-deployment availability and has no
        troop cap.

        Partial deployment is kept on purpose, as ours. The paper's 'valid
        move' (Sec. I-C) describes Warzone's rules. Our env allows deploying
        less than the income (validators.py:119-123; the rest is lost, since
        the income is recomputed every turn), and E2.2's arms must search the
        same move space, so the GA keeps the move space our env and the other
        agents use rather than topping deploys up to the income.
        """
        n = self.map_config.n_territories
        adjacency = self.map_config.adjacency_sets
        owned, troops, income = view['owned'], view['troops'], view['income']
        deployed = 0
        outgoing = {}
        repaired = []
        for src, dst, count in rows:
            if not (0 <= src < n and 0 <= dst < n) or not owned[src]:
                continue
            count = min(max(count, 1), MAX_ORDER_TROOPS)
            if src == dst:
                count = min(count, income - deployed)
                if count <= 0:
                    continue
                deployed += count
            else:
                if dst not in adjacency[src]:
                    continue
                sent = outgoing.get(src, 0)
                count = min(count, troops[src] - 1 - sent)
                if count <= 0:
                    continue
                outgoing[src] = sent + count
            repaired.append((src, dst, count))
            if len(repaired) == self.action_budget:
                break
        return tuple(repaired)

    def _evaluate(self, root, own, opp, pop_own, pop_opp, cache, state_scores, stats) -> np.ndarray:
        """P[i, j] for every pair of the two populations, filling `cache` with the new pairs.

        `state_scores` holds the next states forwarded earlier in the decision,
        so a state that several pairs reach goes through the network once.
        """
        waiting = {}   # next state to forward -> the new pairs that reach it
        queued = []
        step = self.sim.step
        for a in pop_own:
            for b in pop_opp:
                pair = (a, b)
                if pair in cache:
                    continue
                cache[pair] = None   # a duplicate pair later in this generation is stepped once
                next_state, rewards, done = step(root, {own: self._actions[a], opp: self._actions[b]})
                stats['sim_steps'] += 1
                if done:
                    stats['terminal_pairs'] += 1
                    cache[pair] = float(rewards[own])
                    continue
                # Every next state of the root has the same turn and base income,
                # so ownership and troops determine its graphs.
                key = (next_state['territory_ownership'].tobytes(), next_state['territory_troops'].tobytes())
                if key in state_scores:
                    cache[pair] = state_scores[key]
                elif key in waiting:
                    waiting[key].append(pair)
                else:
                    waiting[key] = [pair]
                    queued.append(next_state)
        if queued:
            for (key, pairs), score in zip(waiting.items(), self._state_scores(queued, own, opp, stats)):
                state_scores[key] = score
                for pair in pairs:
                    cache[pair] = score
        stats['pair_evals'] += len(pop_own) * len(pop_opp)
        return np.array([[cache[(a, b)] for b in pop_opp] for a in pop_own], dtype=np.float64)

    def _state_scores(self, states, own, opp, stats) -> np.ndarray:
        """Own's score of each non-terminal state: 0.995 tanh(V_own), or the mirrored mean (class docstring)."""
        own_idx = RiskSimulator.AGENTS.index(own)
        count = len(states)
        if self.mirror:
            states = states + states
            viewers = np.array([own_idx] * count + [1 - own_idx] * count)
        else:
            viewers = np.full(count, own_idx)
        values = np.empty(len(states), dtype=np.float64)
        for start in range(0, len(states), self.max_batch):
            stop = min(start + self.max_batch, len(states))
            batch = batch_state_graphs(states[start:stop], viewers[start:stop], self.map_config,
                                       self.max_regions, self.device)
            with torch.no_grad():
                values[start:stop] = self.policy.value_only(batch).reshape(-1).cpu().numpy()
            stats['forward_calls'] += 1
        stats['value_states'] += len(states)
        scores = NONTERMINAL_SCALE * np.tanh(values)
        if self.mirror:
            return 0.5 * (scores[:count] - scores[count:])
        return scores

    # ------------------------------------------------------------------ evolution

    def _evolve(self, pop: list, fitness: np.ndarray, view: dict) -> list:
        """The next population: the best floor(k * elite_frac) moves (at least one), then children up to k.

        The paper says only that 'the worst performing moves are removed'
        (Sec. II-A). Rounding down is py-risk's num_parents_mating =
        pop_size // 2 with keep_parents=-1 (risk/pygad.py:145, 162 at
        1f60434), read with upstream PyGAD semantics because his PyGAD fork
        is not available. Ties in fitness keep the lower index first (ours).

        A child that duplicates a member is redrawn up to 10 times and then
        kept (its pairs are cache hits, so a duplicate costs nothing). The
        redraw is ours: neither the paper nor py-risk's PyGAD call
        (risk/pygad.py:143-164 at 1f60434) rejects duplicate children. With
        the paper's fixed halves (`_child`), two survivors (matched_100 keeps
        two) give at most two distinct children before mutation, so the
        redraw fires more often there.
        """
        k = self.population
        order = np.argsort(-fitness, kind='stable')    # ties keep the lower index first
        n_parents = min(len(pop), max(1, math.floor(round(k * self.elite_frac, 9))))
        parents = [pop[i] for i in order[:n_parents]]
        new_pop = list(parents)
        members = set(new_pop)
        while len(new_pop) < k:
            for _ in range(11):
                child = self._register(self._child(parents, view))
                if child not in members:
                    break
            new_pop.append(child)
            members.add(child)
        return new_pop

    def _child(self, parents: list, view: dict) -> tuple:
        """Half-and-half crossover of two distinct random parents, per-order mutation, repair.

        Crossover follows the paper: a child takes 'half of the orders
        (genes) from one parent and half from the other' (Sec. II-A). With
        `first` the parent drawn first and L1, L2 the parents' lengths,
        child = first[:ceil(L1 / 2)] + second[ceil(L2 / 2):], at most
        ceil(K / 2) + floor(K / 2) = K rows. The paper says no more than
        that, so this split rule is ours: the child takes the head of one
        parent and the tail of the other, the first parent gives the larger
        half of an odd length and the second the smaller, and the halves
        follow each parent's stored row order (that of the first move
        registered under its canonical key; the paper ignores ordering,
        fn. 4). A one-order parent drawn second thus gives nothing, and two
        one-order parents give a copy of the first.
        Paper/code conflict, recorded here: py-risk instead passes
        crossover_type='single_point' to PyGAD (risk/pygad.py:159 at
        1f60434) over a gene vector of army counts, one per territory (its
        deploy slot) and per directed edge, with a random cut (upstream
        PyGAD semantics; his fork is not available). We follow the paper.

        The two parents are distinct survivors drawn uniformly at random, so
        either can come first: the paper's 'randomly selecting two parents'
        (Sec. II-A), with a uniform draw (ours). With a single survivor
        (k <= 3 at the default elite_frac; the paper always has two parents)
        the child starts as a copy of it. This is our choice; upstream PyGAD
        also mates a lone parent with itself, but Bauer's fork cannot be
        checked.

        Each order then mutates with probability mutation_rate: half the
        time its troops move by a uniform nonzero step in [-4, 4], otherwise
        it is replaced by a fresh masked-random order at the root. The paper
        gives only the rate (25 %, Table VI) and says genes are orders, so
        the rate is per order. The +-4 range is py-risk's
        random_mutation_min_val / max_val (risk/pygad.py:160-161 at
        1f60434). Excluding 0, and replacing half of the mutated orders with
        a fresh masked-random order, are ours. Under upstream PyGAD semantics
        (his fork is not available), py-risk mutates every slot of a fixed
        per-territory and per-edge army vector, empty edges included, so its
        25 % changes far more of a move than ours.
        """
        if len(parents) >= 2:
            i = np.random.randint(len(parents))
            j = np.random.randint(len(parents) - 1)
            if j >= i:
                j += 1
            first, second = self._rows[parents[i]], self._rows[parents[j]]
            rows = list(first[:math.ceil(len(first) / 2)]) + list(second[math.ceil(len(second) / 2):])
            # Repaired parents hold at most K rows each, so this cap never binds.
            rows = rows[:self.action_budget]
        else:
            rows = list(self._rows[parents[0]])
        for r in range(len(rows)):
            if np.random.random() < self.mutation_rate:
                if np.random.random() < 0.5:
                    src, dst, count = rows[r]
                    rows[r] = (src, dst, count + _TROOP_JITTER[np.random.randint(len(_TROOP_JITTER))])
                else:
                    rows[r] = tuple(int(v) for v in self._order_sampler.get_action(view['obs'])[0])
        return self._repair(rows, view)


def _action_rows(action_dict: dict) -> list:
    """The first num_actions rows of an action dict as (src, dst, troops) python ints."""
    actions = np.asarray(action_dict['actions'])
    return [tuple(int(v) for v in actions[i]) for i in range(int(action_dict['num_actions']))]
