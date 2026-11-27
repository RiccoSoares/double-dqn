"""Monte Carlo Tree Search agent for Parallel Risk using Decoupled UCT.

Handles simultaneous-move gameplay where both players act each turn.
Reference: Lanctot et al. (2013) "Monte Carlo Tree Search for Simultaneous Move Games"
"""

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from parallel_risk.env.combat import CombatResolver
from parallel_risk.env.map_config import MapConfig
from parallel_risk.env.validators import ActionValidator


# ---------------------------------------------------------------------------
# Action key helpers
# ---------------------------------------------------------------------------

def _action_to_key(action_dict: dict) -> tuple:
    """Convert action dict to a hashable tuple of (src, dst, troops) rows."""
    n = int(action_dict['num_actions'])
    arr = action_dict['actions']
    return tuple((int(arr[i, 0]), int(arr[i, 1]), int(arr[i, 2])) for i in range(n))


def _key_to_action(key: tuple, max_actions: int = 10) -> dict:
    """Reconstruct action dict from a hashable key.

    The output array is sized `max(len(key), max_actions)` so keys longer
    than the classic default of 10 (i.e. action_budget > 10) don't overflow.
    Env consumers that expect a fixed shape can re-pad downstream.
    """
    size = max(len(key), max_actions)
    arr = np.zeros((size, 3), dtype=np.int32)
    for i, (src, dst, troops) in enumerate(key):
        arr[i] = [src, dst, troops]
    return {'num_actions': len(key), 'actions': arr}


# ---------------------------------------------------------------------------
# RiskSimulator
# ---------------------------------------------------------------------------

class RiskSimulator:
    """Lightweight deterministic game simulator for MCTS rollouts.

    Replicates ParallelRiskEnv step logic with two differences:
    1. Actions are sorted by source territory instead of randomly shuffled.
    2. Operates directly on plain state dicts (no PettingZoo overhead).
    """

    AGENTS = ["agent_0", "agent_1"]

    def __init__(self, map_config: MapConfig, max_turns: int = 100):
        self.map_config = map_config
        self.max_turns = max_turns
        self._agent_index = {agent: idx for idx, agent in enumerate(self.AGENTS)}
        # (name, territories, bonus) per region, in map order
        self._region_items = map_config.region_items

    @staticmethod
    def clone_state(game_state: dict) -> dict:
        return {
            'territory_ownership': game_state['territory_ownership'].copy(),
            'territory_troops':    game_state['territory_troops'].copy(),
            'turn_number':         game_state['turn_number'],
            'income_per_turn':     game_state['income_per_turn'],
            'available_income':    game_state['available_income'].copy(),
        }

    def state_to_obs(self, game_state: dict, agent: str) -> dict:
        """Convert game_state to agent-relative flat obs dict.

        Output is compatible with MaskedRandomAgentRLlib.get_action_raw().
        Mirrors ParallelRiskEnv._get_observation() exactly.
        """
        agent_idx = self._agent_index[agent]
        ownership_array = game_state['territory_ownership']

        # Agent-relative ownership: +1=self, -1=enemy
        ownership = np.where(ownership_array == agent_idx, np.int8(1), np.int8(-1))

        # Region control, and the income the agent will have on its coming turn
        # (base + bonuses of the regions it fully owns now) — the same number
        # env.step() recomputes at the start of that turn. Not the stored
        # available_income, which until 2026-10-14 was the leftover of the
        # previous turn's deploys (see ParallelRiskEnv._build_observation).
        ownership_list = ownership_array.tolist()
        region_control = np.zeros(len(self._region_items), dtype=np.int8)
        income = game_state['income_per_turn']
        for i, (_region_name, territories, bonus) in enumerate(self._region_items):
            for territory in territories:
                if ownership_list[territory] != agent_idx:
                    break
            else:
                region_control[i] = 1
                income += bonus

        return {
            'territory_ownership': ownership,
            'territory_troops': game_state['territory_troops'].copy(),
            'adjacency_matrix': self.map_config.adjacency_matrix.copy(),
            'available_income': np.array([income], dtype=np.int32),
            'turn_number': np.array([game_state['turn_number']], dtype=np.int32),
            'region_control': region_control,
        }

    def _income_from(self, ownership: list, agent_idx: int, base_income: int) -> int:
        """Base income + bonuses of the regions fully owned by agent_idx (ownership: python list)."""
        income = base_income
        for _region_name, territories, bonus in self._region_items:
            for territory in territories:
                if ownership[territory] != agent_idx:
                    break
            else:
                income += bonus
        return income

    def _calculate_income(self, game_state: dict, agent: str) -> int:
        """Base income + region bonuses. Mirrors env._calculate_income()."""
        return self._income_from(game_state['territory_ownership'].tolist(),
                                 self._agent_index[agent], game_state['income_per_turn'])

    def step(self, game_state: dict, actions: dict) -> tuple:
        """Execute one turn deterministically. Does NOT mutate input.

        Mirrors ParallelRiskEnv.step() on python-list mirrors of the state
        arrays, with actions sorted by source instead of shuffled.

        Args:
            game_state: Current game state dict.
            actions: {'agent_0': action_dict, 'agent_1': action_dict}

        Returns:
            (next_state, rewards_dict, done_bool)
        """
        ownership_array = game_state['territory_ownership']
        troops_array = game_state['territory_troops']
        ownership = ownership_array.tolist()
        troops = troops_array.tolist()
        available_income = game_state['available_income'].copy()
        base_income = game_state['income_per_turn']
        agent_index = self._agent_index

        # Recalculate income at turn start (mirrors env.step())
        for agent in self.AGENTS:
            available_income[agent] = self._income_from(ownership, agent_index[agent], base_income)

        # Collect and classify actions (validator reads the live mutating mirrors —
        # intentional, matches env behavior: later actions see earlier updates)
        validator = ActionValidator(
            {'territory_ownership': ownership, 'territory_troops': troops,
             'available_income': available_income},
            self.map_config, self.AGENTS)
        all_actions = []
        for agent in self.AGENTS:
            if agent in actions:
                all_actions.extend(validator.parse_actions(agent, actions[agent]))

        # Sort by source for determinism (replaces random.shuffle); stable, so
        # agent_0's rows stay ahead of agent_1's within a source
        all_actions.sort(key=lambda action: action[1])

        # Execute validated actions
        validate = validator.validate
        for agent, source, dest, count, action_type in all_actions:
            agent_idx = agent_index[agent]
            if not validate(agent_idx, source, dest, count, action_type):
                continue

            if action_type == 'deploy':
                troops[dest] += count
                available_income[agent] -= count

            elif action_type == 'transfer':
                troops[source] -= count
                troops[dest] += count

            else:  # attack
                troops[source] -= count
                defending_troops = troops[dest]
                result, surviving_troops = CombatResolver.resolve(count, defending_troops)

                if result == 'attacker_wins':
                    ownership[dest] = agent_idx
                    troops[dest] = surviving_troops
                else:
                    attacker_casualties = int(defending_troops * 0.6)
                    troops[source] += max(0, count - attacker_casualties)
                    troops[dest] = surviving_troops

        turn_number = game_state['turn_number'] + 1
        # The state carries the income each agent will have on its coming turn
        # (mirrors env.step(), which stores the same at its end since 2026-10-14),
        # not what was left after this turn's deploys.
        state = {
            'territory_ownership': np.array(ownership, dtype=ownership_array.dtype),
            'territory_troops': np.array(troops, dtype=troops_array.dtype),
            'turn_number': turn_number,
            'income_per_turn': base_income,
            'available_income': {agent: self._income_from(ownership, agent_index[agent], base_income)
                                 for agent in self.AGENTS},
        }
        rewards, done = self._terminal_from(ownership, turn_number)
        return state, rewards, done

    def _check_terminal(self, state: dict) -> tuple:
        """Returns (rewards_dict, done_bool). Mirrors env._check_termination()."""
        return self._terminal_from(state['territory_ownership'].tolist(), state['turn_number'])

    def _terminal_from(self, ownership: list, turn_number: int) -> tuple:
        """_check_terminal on a python-list view of territory ownership."""
        agents = self.AGENTS
        no_rewards = {a: 0.0 for a in agents}

        territory_counts = {a: ownership.count(i) for i, a in enumerate(agents)}

        # Victory: one agent owns all territories
        for agent, count in territory_counts.items():
            if count == self.map_config.n_territories:
                rewards = {a: (1.0 if a == agent else -1.0) for a in agents}
                return rewards, True

        # Elimination: one agent has 0 territories
        eliminated = [a for a, c in territory_counts.items() if c == 0]
        if eliminated:
            remaining = [a for a in agents if a not in eliminated]
            if len(remaining) == 1:
                winner = remaining[0]
                rewards = {a: (1.0 if a == winner else -1.0) for a in agents}
                return rewards, True

        # Turn limit
        if turn_number >= self.max_turns:
            return no_rewards, True

        return no_rewards, False


# ---------------------------------------------------------------------------
# DUCT tree node
# ---------------------------------------------------------------------------

@dataclass
class DuctNode:
    """Node in the Decoupled UCT tree.

    Each player has independent per-action statistics:
        stats['agent_0'][action_key] = {'q': float, 'n': int, 'p': float}
    where p is the raw log-prior `policy_fn` gave the action (0.0 without a
    policy_fn), at a noised root too.

    Joint action (a0_key, a1_key) maps to exactly one child node.
    available_actions is grown by progressive widening.

    root_noise is set only on a root that `DuctMCTS.apply_root_dirichlet`
    noised: {agent_id: (noise_frac, {action_key: eta})}, the noise fraction
    and the Dirichlet draw over the actions known at noise time. It stays
    apart from the stored priors; `DuctMCTS._puct_priors` mixes it in when
    the selection reads them.
    """

    game_state: dict
    parent: Optional['DuctNode']
    parent_joint_key: Optional[tuple]
    is_terminal: bool
    terminal_rewards: Optional[dict]

    available_actions: dict = field(
        default_factory=lambda: {'agent_0': [], 'agent_1': []}
    )
    stats: dict = field(
        default_factory=lambda: {'agent_0': {}, 'agent_1': {}}
    )
    children: dict = field(default_factory=dict)  # (a0_key, a1_key) -> DuctNode
    visit_count: int = 0
    root_noise: Optional[dict] = None


# ---------------------------------------------------------------------------
# Decoupled UCT
# ---------------------------------------------------------------------------

# How a critic scores a non-terminal leaf for the two agents (see
# `DuctMCTS._leaf_value`) and how each of its views enters that score
# (`DuctMCTS._critic_view`); the first of each is the default.
VALUE_PERSPECTIVES = ('agent_0', 'antisymmetric')
LEAF_SQUASHES = ('none', 'tanh')


class DuctMCTS:
    """Decoupled UCT for simultaneous-move games.

    Reference: Lanctot et al. (2013) "Monte Carlo Tree Search for
    Simultaneous Move Games: A Case Study in the Spatial Game Blokus Duo"
    """

    def __init__(
        self,
        simulator: RiskSimulator,
        action_sampler_0,
        action_sampler_1,
        uct_c: float = 1.41,
        pw_alpha: float = 0.5,
        max_rollout_turns: int = 50,
        value_fn=None,
        policy_fn=None,
        c_puct: float = 1.4,
        evaluator=None,
        rollout_sampler_0=None,
        rollout_sampler_1=None,
        value_perspective: str = 'agent_0',
        terminal_scale: float = 1.0,
        leaf_squash: str = 'none',
    ):
        if value_perspective not in VALUE_PERSPECTIVES:
            raise ValueError(f"value_perspective must be one of {VALUE_PERSPECTIVES}, got {value_perspective!r}")
        if leaf_squash not in LEAF_SQUASHES:
            raise ValueError(f"leaf_squash must be one of {LEAF_SQUASHES}, got {leaf_squash!r}")
        if not (math.isfinite(terminal_scale) and terminal_scale > 0):
            raise ValueError(f"terminal_scale must be a finite number > 0, got {terminal_scale!r}")
        self.sim = simulator
        self.samplers = {'agent_0': action_sampler_0, 'agent_1': action_sampler_1}
        # Samplers for random playouts at leaves (used only when value_fn is
        # None). Default: the widening samplers, as before. A separate pair
        # lets policy-proposed widening keep masked-random rollouts
        # (EXPERIMENT_LOG 16's value-head ablation) instead of sampling the
        # policy at every rollout turn.
        self.rollout_samplers = {
            'agent_0': rollout_sampler_0 if rollout_sampler_0 is not None else action_sampler_0,
            'agent_1': rollout_sampler_1 if rollout_sampler_1 is not None else action_sampler_1,
        }
        self.uct_c = uct_c
        self.pw_alpha = pw_alpha
        self.max_rollout_turns = max_rollout_turns
        # Optional neural value function for AlphaZero-style leaf evaluation.
        # Signature: value_fn(game_state: dict, agent_id: str) -> float
        # When None, falls back to random rollouts (default MCTS behaviour).
        self.value_fn = value_fn
        # Which views of value_fn score a non-terminal leaf (`_leaf_value`):
        # 'agent_0' (default) reads agent_0's view V0 and gives agent_1 -V0;
        # 'antisymmetric' reads both and scores (V0 - V1) / 2 for agent_0,
        # its negation for agent_1. A critic trained on both seats need not
        # be antisymmetric (V1 != -V0), so the two differ.
        self.value_perspective = value_perspective
        # Two more options for a search that scores leaves with value_fn (a
        # rollout search ignores both: its playouts score +-1 / 0, like its
        # terminals). terminal_scale W: a decided game backs up +-W instead
        # of the simulator's +-1, at expansion and at the root
        # (`_terminal_value`); a turn-limit draw stays 0. A critic trained on
        # a shaped return can rate a position next to a conquest above 1,
        # above the win itself; a W above its range lets the win dominate.
        # leaf_squash 'tanh': each view of value_fn enters the leaf value as
        # NONTERMINAL_SCALE * tanh(V), the GA's bounded score, strictly
        # inside +-1 (`_critic_view`); 'none' (default) takes V as it is.
        self.terminal_scale = float(terminal_scale)
        self.leaf_squash = leaf_squash
        if leaf_squash == 'tanh':
            # The GA's constant, imported here rather than at the top: that
            # module imports this one, and torch.
            from parallel_risk.agents.ga_move_search_agent import NONTERMINAL_SCALE
            self._leaf_scale = NONTERMINAL_SCALE
        # Optional neural policy function for PUCT-guided selection.
        # Signature: policy_fn(game_state: dict, agent_id: str, action_dict: dict) -> float
        # Returns the summed log-prob of the given action under the policy.
        # When None, selection uses vanilla UCT (unchanged behaviour).
        self.policy_fn = policy_fn
        self.c_puct = c_puct
        # Optional object owning value_fn/policy_fn state that must not
        # outlive a search (a per-search cache of network outputs, see
        # `parallel_risk.agents.mcts_gnn_agent.GNNEvaluator`). Its
        # `new_search()` is called at the start of `make_root`.
        self.evaluator = evaluator

    # ------------------------------------------------------------------
    # Evaluation requests
    #
    # Every step of the search that can need a network output exists in two
    # forms. The generator (`*_gen`) yields an evaluation request -- a list
    # of (game_state, agent_id) pairs whose graphs the evaluator has not
    # cached -- and continues once the caller has filled the cache. The plain
    # method of the same name runs that generator through `drive`, which
    # serves every request on the spot with the evaluator's single-graph
    # forward, so it computes exactly what it always did. Existing callers
    # use the plain methods; the lockstep driver in
    # parallel_risk/training/mcts_gnn/lockstep.py steps the generators of
    # many games and serves all their requests with one batched forward per
    # round. Without an evaluator (MCTS-uniform) the generators never yield.
    # Both forms make the same sampler calls and random draws in the same
    # order: a request only moves a pure function of the state earlier.
    # ------------------------------------------------------------------

    def drive(self, gen):
        """Run a search generator to completion on the synchronous path.

        Each request the generator yields is served at once by
        `self.evaluator.evaluate`, one graph at a time, so the numbers are
        those of the unbatched search. Returns the generator's return value.
        """
        try:
            request = next(gen)
            while True:
                if self.evaluator is None:
                    raise RuntimeError(
                        "the search requested a network evaluation but no evaluator is set")
                for game_state, agent_id in request:
                    self.evaluator.evaluate(game_state, agent_id)
                request = gen.send(None)
        except StopIteration as stop:
            return stop.value

    def _missing(self, game_state: dict, agent_ids) -> list:
        """The (game_state, agent_id) pairs among `agent_ids` the evaluator has not cached."""
        evaluator = self.evaluator
        if evaluator is None:
            return []
        return [(game_state, agent_id) for agent_id in agent_ids
                if not evaluator.has(game_state, agent_id)]

    def _node_request(self, game_state: dict) -> list:
        """Graphs a fresh non-terminal node will ask for, requested together.

        Both agents' graphs when priors are needed (policy_fn set), the
        views the leaf value reads when only it is (value_fn set: agent_0's
        alone, both under value_perspective='antisymmetric'), none
        otherwise. So a child's value and both priors arrive in one round of
        a lockstep driver instead of three.
        """
        if self.policy_fn is not None:
            return self._missing(game_state, self.sim.AGENTS)
        if self.value_fn is not None:
            return self._missing(game_state, self._value_agents())
        return []

    def _value_agents(self) -> list:
        """The agents whose value_fn view a leaf value reads (`_leaf_value`)."""
        if self.value_perspective == 'antisymmetric':
            return self.sim.AGENTS
        return self.sim.AGENTS[:1]

    def _add_sampled_action_gen(self, node: DuctNode, agent_id: str):
        """Sample one action for `agent_id` at `node` and register it.

        Uses the agent's sampler to draw a candidate action, adds it to the
        node's available_actions if new, and pre-seeds the stats dict with
        its raw log-prior from policy_fn (when set) so `_puct_select` can
        read it without an extra forward pass. At a noised root too: the
        root's Dirichlet noise is mixed in at read time (`_puct_priors`),
        never stored. When policy_fn is None, prior is 0.0
        (exp(0)=1, harmless for the vanilla UCT branch which ignores 'p').

        Yields a request for the (state, agent) graph when the prior needs a
        forward the evaluator has not run yet. Returns True if a new action
        was added, False if the sampler returned a duplicate. Callers rely
        on this signal for exhaustion detection (progressive widening +
        `apply_root_dirichlet`).
        """
        sampler = self.samplers[agent_id]
        if getattr(sampler, 'wants_state', False):
            # The sampler proposes from the same cached forward the prior
            # below needs, so ask for the graph once, before both.
            request = self._missing(node.game_state, (agent_id,))
            if request:
                yield request
            action_dict = sampler.get_action_for_state(node.game_state, agent_id)
        else:
            obs = self.sim.state_to_obs(node.game_state, agent_id)
            action_dict = sampler.get_action_raw(obs)
        key = _action_to_key(action_dict)
        if key in node.available_actions[agent_id]:
            return False
        node.available_actions[agent_id].append(key)
        if key not in node.stats[agent_id]:
            prior = 0.0
            if self.policy_fn is not None:
                request = self._missing(node.game_state, (agent_id,))
                if request:
                    yield request
                prior = self.policy_fn(node.game_state, agent_id, action_dict)
            node.stats[agent_id][key] = {'q': 0.0, 'n': 0, 'p': prior}
        return True

    def _add_sampled_action(self, node: DuctNode, agent_id: str) -> bool:
        """Synchronous `_add_sampled_action_gen`."""
        return self.drive(self._add_sampled_action_gen(node, agent_id))

    def make_root_gen(self, game_state: dict):
        """Generator form of `make_root`: yields the root's graph request, returns the node."""
        if self.evaluator is not None:
            self.evaluator.new_search()
        state = RiskSimulator.clone_state(game_state)
        _, done = self.sim._check_terminal(state)
        node = DuctNode(
            game_state=state,
            parent=None,
            parent_joint_key=None,
            is_terminal=done,
            terminal_rewards=None,
        )
        if done:
            rewards, _ = self.sim._check_terminal(state)
            node.terminal_rewards = self._terminal_value(rewards)
        else:
            request = self._node_request(state)
            if request:
                yield request
            # Seed each player's action list with one sampled action (+ prior)
            for agent in self.sim.AGENTS:
                yield from self._add_sampled_action_gen(node, agent)
        return node

    def make_root(self, game_state: dict) -> DuctNode:
        """Create root node from current game state.

        Every search starts here (get_action and the self-play loops call it
        directly), so this is where the evaluator, if any, is told a new
        search begins.
        """
        return self.drive(self.make_root_gen(game_state))

    def search_gen(self, root: DuctNode, budget: int):
        """Generator form of `run`: `budget` MCTS iterations from root."""
        for _ in range(budget):
            node, path = yield from self._select_gen(root)
            if node.is_terminal:
                rewards = node.terminal_rewards
            else:
                rewards = yield from self._rollout_gen(node.game_state)
            self._backprop(path, node, rewards)

    def run(self, root: DuctNode, budget: int) -> None:
        """Execute `budget` MCTS iterations from root."""
        self.drive(self.search_gen(root, budget))

    def best_action(self, root: DuctNode, agent_id: str) -> dict:
        """Return most-visited action for agent_id at root."""
        best_key = None
        best_n = -1
        for key in root.available_actions[agent_id]:
            n = root.stats[agent_id].get(key, {}).get('n', 0)
            if n > best_n:
                best_n = n
                best_key = key
        if best_key is None:
            # No stats yet (budget=0): fall back to first available action
            best_key = root.available_actions[agent_id][0]
        return _key_to_action(best_key)

    def policy_target(self, root: DuctNode, agent_id: str) -> dict:
        """Normalized visit distribution over the root's available actions.

        Returns {action_key: probability}. If every action has zero visits
        (e.g. budget=0), returns a uniform distribution over available actions.
        Distillation targets for MCTS+GNN training read from this.
        """
        counts = {
            key: float(root.stats[agent_id].get(key, {}).get('n', 0))
            for key in root.available_actions[agent_id]
        }
        total = sum(counts.values())
        if total <= 0:
            k = len(counts)
            if k == 0:
                return {}
            return {key: 1.0 / k for key in counts}
        return {key: n / total for key, n in counts.items()}

    def apply_root_dirichlet(self, root: DuctNode, alpha: float = 0.3,
                             noise_frac: float = 0.25,
                             min_actions: int = 8, rng=None) -> None:
        """Draw Dirichlet noise for the root's PUCT priors and record it on the root.

        AlphaZero-style: for each agent, ensure at least `min_actions`
        candidates are known (calling the sampler if the seeded set is
        smaller), then draw one `Dirichlet(alpha, k)` over them and record
        it with `noise_frac` in `root.root_noise`. The stored priors stay
        the raw log-priors; `_puct_priors` mixes the noise in, in
        probability space, whenever the selection reads them:
            P = (1 - frac) * softmax(raw priors over all current keys) + frac * eta
        with eta = 0 for candidates progressive widening adds after the
        draw. So the noise keeps exactly `frac` of the root prior for the
        whole search, and a later candidate gets (1 - frac) times its
        softmax share. Writing log(P) into the stored priors used to leave
        later candidates, whose raw log-priors are tens of nats lower, with
        almost no prior.

        Softmax-normalizing the raw priors before mixing matters — otherwise
        `exp(raw_log_prob)` on our huge joint action space is ~1e-8 or less
        and the noise term dominates every key uniformly, defeating exploration.

        `min_actions` guards against the degenerate case where `make_root`
        seeded only 1 action per agent: `Dirichlet([alpha])` with k=1 always
        samples [1.0] and injects zero noise.

        No-op when `noise_frac <= 0` or when the sampler yields no candidates.
        Raises ValueError when `noise_frac` is above 1 (1 - frac < 0 would
        make some priors negative) or NaN, before the root is widened or
        `rng` draws, so a bad configuration fails at the first noised root
        and leaves the root and `rng` untouched.
        A second call on the same root draws again over the current
        candidates and replaces the first draw.
        Accepts a numpy Generator `rng` for reproducibility; falls back to a
        fresh default_rng() if None.
        """
        self.drive(self.apply_root_dirichlet_gen(root, alpha=alpha, noise_frac=noise_frac,
                                                 min_actions=min_actions, rng=rng))

    def apply_root_dirichlet_gen(self, root: DuctNode, alpha: float = 0.3,
                                 noise_frac: float = 0.25,
                                 min_actions: int = 8, rng=None):
        """Generator form of `apply_root_dirichlet` (yields while widening the root).

        noise_frac is checked at the first step, before anything else runs.
        """
        if noise_frac <= 0.0:   # -inf included; NaN is not, and fails below
            return
        if math.isnan(noise_frac) or noise_frac > 1.0:
            raise ValueError(f"noise_frac must be at most 1 (0 or below for no noise), got {noise_frac}")
        if rng is None:
            rng = np.random.default_rng()
        for agent in self.sim.AGENTS:
            # Widen the action set to at least min_actions (stop early if
            # the sampler is stuck returning duplicates).
            consec_dupes = 0
            while len(root.available_actions[agent]) < min_actions:
                if root.is_terminal:
                    break
                added = yield from self._add_sampled_action_gen(root, agent)
                if not added:
                    consec_dupes += 1
                    if consec_dupes >= 3:
                        break
                else:
                    consec_dupes = 0

            keys = list(root.available_actions[agent])
            k = len(keys)
            if k == 0:
                continue

            noise = rng.dirichlet([alpha] * k)
            for key in keys:
                if key not in root.stats[agent]:
                    root.stats[agent][key] = {'q': 0.0, 'n': 0, 'p': 0.0}
            # Recorded, not mixed into the stored raw log-priors:
            # `_puct_priors` mixes it in at read time.
            if root.root_noise is None:
                root.root_noise = {}
            root.root_noise[agent] = (noise_frac, dict(zip(keys, noise.tolist())))

    def sampled_action(self, root: DuctNode, agent_id: str,
                       temperature: float = 1.0) -> dict:
        """Return an action sampled from `n^(1/T) / sum n^(1/T)`.

        T <= 1e-3 falls back to `best_action` (argmax over visits) to avoid
        numerical blowups. Standard AlphaZero-style: T=1 for early moves
        (exploration), T~0 later (exploitation).
        """
        if temperature <= 1e-3:
            return self.best_action(root, agent_id)
        keys = list(root.available_actions[agent_id])
        if not keys:
            raise RuntimeError(f"No available actions at root for {agent_id}")
        counts = np.array([
            float(root.stats[agent_id].get(k, {}).get('n', 0))
            for k in keys
        ])
        if counts.sum() <= 0:
            # No visits yet: uniform sample.
            probs = np.ones(len(keys)) / len(keys)
        else:
            scaled = counts ** (1.0 / temperature)
            probs = scaled / scaled.sum()
        idx = int(np.random.choice(len(keys), p=probs))
        return _key_to_action(keys[idx])

    def _select(self, root: DuctNode) -> tuple:
        """Synchronous `_select_gen`."""
        return self.drive(self._select_gen(root))

    def _select_gen(self, root: DuctNode):
        """Traverse tree using UCT. Returns (leaf_node, path).

        path entries are (node, a0_key, a1_key). Yields the requests of
        progressive widening and, at expansion, the child's graphs (both
        agents together) before the child's actions are seeded.
        """
        node = root
        path = []

        while not node.is_terminal and node.visit_count > 0:
            # Progressive widening: grow each player's action set if needed.
            # Guard against sampler exhaustion by counting consecutive duplicates.
            for agent in self.sim.AGENTS:
                consec_dupes = 0
                attempts = 0
                while node.visit_count ** self.pw_alpha > len(node.available_actions[agent]):
                    added = yield from self._add_sampled_action_gen(node, agent)
                    if added:
                        consec_dupes = 0
                    else:
                        consec_dupes += 1
                        if consec_dupes >= 3:
                            break  # sampler stuck: give up widening at this node
                    attempts += 1
                    if attempts > 20:
                        break

            a0 = self._select_action(node, 'agent_0')
            a1 = self._select_action(node, 'agent_1')
            joint_key = (a0, a1)
            path.append((node, a0, a1))

            if joint_key not in node.children:
                # Expansion: simulate the joint action and create a child
                actions = {
                    'agent_0': _key_to_action(a0),
                    'agent_1': _key_to_action(a1),
                }
                next_state, rewards, done = self.sim.step(node.game_state, actions)
                child = DuctNode(
                    game_state=next_state,
                    parent=node,
                    parent_joint_key=joint_key,
                    is_terminal=done,
                    terminal_rewards=self._terminal_value(rewards) if done else None,
                )
                if not done:
                    request = self._node_request(next_state)
                    if request:
                        yield request
                    for agent in self.sim.AGENTS:
                        yield from self._add_sampled_action_gen(child, agent)
                node.children[joint_key] = child
                return child, path

            node = node.children[joint_key]

        return node, path

    def _select_action(self, node: DuctNode, agent_id: str) -> tuple:
        """Dispatch to PUCT when a policy_fn is set, otherwise vanilla UCT."""
        if self.policy_fn is None:
            return self._uct_select(node, agent_id)
        return self._puct_select(node, agent_id)

    def _uct_select(self, node: DuctNode, agent_id: str) -> tuple:
        """Select action for one player using UCT formula."""
        N = node.visit_count
        best_key = None
        best_score = -math.inf

        for key in node.available_actions[agent_id]:
            s = node.stats[agent_id].get(key)
            if s is None or s['n'] == 0:
                return key  # unvisited action gets priority
            score = s['q'] + self.uct_c * math.sqrt(math.log(N) / s['n'])
            if score > best_score:
                best_score = score
                best_key = key

        return best_key

    def _puct_select(self, node: DuctNode, agent_id: str) -> tuple:
        """PUCT selection: Q + c_puct * P * sqrt(N_parent) / (1 + n).

        Priors P (`_puct_priors`) are softmax-normalized across the
        currently-known action set at this node so they sum to 1 (standard
        AlphaZero behavior). Without this normalization, `exp(raw_log_prob)`
        on a large joint action space (tens of nats below zero for ours)
        makes the prior term ~1e-8 or less — orders of magnitude smaller
        than Q — and PUCT collapses to pure Q-argmax. The stored `s['p']`
        is the raw log-prior from `policy_fn`, at a noised root too;
        softmax happens at read time, and so does the mixing with a root's
        Dirichlet noise.

        Unvisited actions are returned immediately (same fallback as
        `_uct_select`) so priors don't starve exploration.
        """
        keys = node.available_actions[agent_id]
        if not keys:
            raise RuntimeError(f"_puct_select: no available actions for {agent_id}")
        priors = self._puct_priors(node, agent_id)

        sqrt_N = math.sqrt(max(node.visit_count, 1))
        best_key = None
        best_score = -math.inf

        for key, p in zip(keys, priors):
            s = node.stats[agent_id].get(key)
            if s is None or s['n'] == 0:
                return key
            score = s['q'] + self.c_puct * p * sqrt_N / (1 + s['n'])
            if score > best_score:
                best_score = score
                best_key = key

        return best_key

    def _puct_priors(self, node: DuctNode, agent_id: str) -> list:
        """The priors P `_puct_select` reads, aligned with node.available_actions[agent_id].

        The softmax of the stored raw log-priors over the currently-known
        actions. At a root `apply_root_dirichlet` noised, (1 - frac) times
        that plus frac times the Dirichlet draw, which is 0 for actions
        added after it: the noise keeps exactly frac of the prior however
        many actions progressive widening adds.
        """
        keys = node.available_actions[agent_id]
        raw = [float(node.stats[agent_id].get(k, {}).get('p', 0.0)) for k in keys]
        max_p = max(raw)
        exps = [math.exp(p - max_p) for p in raw]  # log-sum-exp for stability
        z = sum(exps) or 1.0
        noise = node.root_noise.get(agent_id) if node.root_noise is not None else None
        if noise is None:
            return [e / z for e in exps]
        noise_frac, eta = noise
        return [(1.0 - noise_frac) * (e / z) + noise_frac * eta.get(k, 0.0)
                for k, e in zip(keys, exps)]

    def _rollout(self, game_state: dict) -> dict:
        """Synchronous `_rollout_gen`."""
        return self.drive(self._rollout_gen(game_state))

    def _rollout_gen(self, game_state: dict):
        """Evaluate a leaf node.

        If a value_fn was provided (AlphaZero mode), scores the leaf with it
        (`_leaf_value`), yielding the request for the graphs it reads first
        when they are not cached. Otherwise runs a random playout (standard
        MCTS).
        """
        if self.value_fn is not None:
            request = self._missing(game_state, self._value_agents())
            if request:
                yield request
            v = self._leaf_value(game_state)
            return {'agent_0': v, 'agent_1': -v}

        state = RiskSimulator.clone_state(game_state)
        for _ in range(self.max_rollout_turns):
            rewards, done = self.sim._check_terminal(state)
            if done:
                return rewards
            actions = {}
            for agent in self.sim.AGENTS:
                obs = self.sim.state_to_obs(state, agent)
                actions[agent] = self.rollout_samplers[agent].get_action_raw(obs)
            state, rewards, done = self.sim.step(state, actions)
            if done:
                return rewards
        return {'agent_0': 0.0, 'agent_1': 0.0}

    def _leaf_value(self, game_state: dict) -> float:
        """agent_0's value of a non-terminal leaf under value_fn; agent_1's is its negation.

        With v_a = `_critic_view(s, a)` (V(s, a), squashed under
        leaf_squash='tanh'): value_perspective='agent_0' scores v_agent_0;
        'antisymmetric' scores (v_agent_0 - v_agent_1) / 2, the mean of
        agent_0's view and the negation of agent_1's, so the score does not
        depend on which seat's view is read. 'antisymmetric' with 'tanh' is
        the GA's mirrored score 0.995 * (tanh V_own - tanh V_opp) / 2 for
        either seat, and 'agent_0' with 'tanh' its unmirrored score for
        agent_0 (parallel_risk/agents/ga_move_search_agent.py).
        """
        v = self._critic_view(game_state, 'agent_0')
        if self.value_perspective == 'antisymmetric':
            v = (v - self._critic_view(game_state, 'agent_1')) / 2
        return v

    def _critic_view(self, game_state: dict, agent_id: str) -> float:
        """value_fn's view of agent_id as it enters `_leaf_value`: V, or NONTERMINAL_SCALE * tanh(V)."""
        v = self.value_fn(game_state, agent_id)
        if self.leaf_squash == 'tanh':
            # np.tanh, as the GA squashes its batch: math.tanh differs from it
            # in the last bit for some inputs.
            v = self._leaf_scale * float(np.tanh(v))
        return v

    def _terminal_value(self, rewards: dict) -> dict:
        """A finished game's rewards as the search backs them up.

        With value_fn set, a decided game scores +-terminal_scale instead of
        the simulator's +-1; a turn-limit draw stays 0. Without it (random
        playouts) the simulator's rewards, on the scale of the playouts.
        """
        if self.value_fn is None or self.terminal_scale == 1.0:
            return rewards
        return {agent: self.terminal_scale * r for agent, r in rewards.items()}

    def _backprop(self, path: list, leaf: DuctNode, rewards: dict) -> None:
        """Update visit counts and Q-values along the path."""
        leaf.visit_count += 1
        for node, a0, a1 in reversed(path):
            node.visit_count += 1
            for agent, key in [('agent_0', a0), ('agent_1', a1)]:
                r = rewards[agent]
                if key not in node.stats[agent]:
                    node.stats[agent][key] = {'q': 0.0, 'n': 0, 'p': 0.0}
                s = node.stats[agent][key]
                s['n'] += 1
                s['q'] += (r - s['q']) / s['n']  # incremental mean


# ---------------------------------------------------------------------------
# MCTSAgent
# ---------------------------------------------------------------------------

class MCTSAgent:
    """Agent using Decoupled UCT for simultaneous-move game play.

    Usage:
        agent = MCTSAgent.from_env(env, simulation_budget=200)
        action = agent.get_action(env.game_state, 'agent_0')

    Note: get_action takes full game_state, not an observation dict.
    """

    def __init__(
        self,
        map_config: MapConfig,
        simulation_budget: int = 200,
        max_rollout_turns: int = 50,
        uct_c: float = 1.41,
        pw_alpha: float = 0.5,
        action_budget: int = 5,
        max_troops: int = 20,
        max_turns: int = 100,
        value_fn=None,
    ):
        from parallel_risk.agents.masked_random_agent import MaskedRandomAgentRLlib

        self.simulation_budget = simulation_budget
        simulator = RiskSimulator(map_config, max_turns=max_turns)
        sampler_0 = MaskedRandomAgentRLlib(
            n_territories=map_config.n_territories,
            adjacency_matrix=map_config.adjacency_matrix,
            action_budget=action_budget,
            max_troops=max_troops,
        )
        sampler_1 = MaskedRandomAgentRLlib(
            n_territories=map_config.n_territories,
            adjacency_matrix=map_config.adjacency_matrix,
            action_budget=action_budget,
            max_troops=max_troops,
        )
        self.mcts = DuctMCTS(
            simulator=simulator,
            action_sampler_0=sampler_0,
            action_sampler_1=sampler_1,
            uct_c=uct_c,
            pw_alpha=pw_alpha,
            max_rollout_turns=max_rollout_turns,
            value_fn=value_fn,
        )

    @classmethod
    def from_env(cls, env, simulation_budget: int = 200, value_fn=None, **kwargs) -> 'MCTSAgent':
        """Create MCTSAgent from a ParallelRiskEnv instance."""
        if hasattr(env, 'env'):
            base_env = env.env
        else:
            base_env = env
        return cls(
            map_config=base_env.map_config,
            simulation_budget=simulation_budget,
            max_turns=base_env.max_turns,
            value_fn=value_fn,
            **kwargs,
        )

    def get_action(self, game_state: dict, agent_id: str) -> dict:
        """Run MCTS and return the best action for agent_id.

        Args:
            game_state: Full game state dict from env.game_state.
            agent_id: 'agent_0' or 'agent_1'.

        Returns:
            Action dict {'num_actions': int, 'actions': np.ndarray((10,3))}.
        """
        root = self.mcts.make_root(game_state)
        self.mcts.run(root, self.simulation_budget)
        return self.mcts.best_action(root, agent_id)
