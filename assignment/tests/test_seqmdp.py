"""Bins, masks, action table and features of the sequential MDP (SPEC.md §4, §5.1, §13)."""
import torch  # noqa: F401
import assignment.maps  # noqa: F401

import random

import numpy as np
try:
    import pytest
except ImportError:  # the shared interpreter has no pytest
    from assignment.tests import minipytest as pytest

from parallel_risk.env.map_config import MapRegistry
from parallel_risk.env.parallel_risk_env import ParallelRiskEnv
from parallel_risk.env.combat import CombatResolver
from parallel_risk.training.torchrl.graph_wrapper import env_to_graph
from assignment.config import TRAIN_MAPS, K, NB
from assignment.seqmdp import MapTable, MicroState, bin_counts, legal_mask, features


def test_bin_table():
    expect = {1: ([1, 1, 1, 1], [0, 0, 0, 1]), 2: ([1, 1, 2, 2], [0, 1, 0, 1]),
              3: ([1, 2, 3, 3], [1, 1, 0, 1]), 4: ([1, 2, 3, 4], [1, 1, 1, 1]),
              7: ([2, 4, 6, 7], [1, 1, 1, 1])}
    for X, (c, v) in expect.items():
        cc, vv = bin_counts(np.array([X]))
        assert cc[0].tolist() == c and vv[0].astype(int).tolist() == v
    cc, vv = bin_counts(np.array([0]))
    assert not vv.any()
    for X in range(1, 40):
        cc, vv = bin_counts(np.array([X]))
        counts = cc[0][vv[0]]
        assert len(set(counts.tolist())) == len(counts)      # no two legal bins send the same count
        assert counts.max() == X and counts.min() >= 1


@pytest.mark.parametrize('name', list(TRAIN_MAPS) + ['grid_30', 'hub_ring_30'])
def test_action_table_roundtrip(name):
    t = MapTable(name, 5)
    assert t.A == NB * t.E + NB * t.n + 1
    for a in range(t.A):
        kind = t.decode(a)
        if kind[0] == 'stop':
            assert a == t.STOP
        elif kind[0] == 'move':
            _, e, u, v, k = kind
            assert t.move_index(e, k) == a and t.cfg.adjacency_matrix[u, v] == 1
        else:
            _, u, k = kind
            assert t.deploy_index(u, k) == a


@pytest.mark.parametrize('name', list(TRAIN_MAPS) + ['grid_30'])
def test_base_features_match_env_to_graph(name):
    env = ParallelRiskEnv(map_name=name)
    obs, _ = env.reset()
    t = MapTable(name, 5)
    ft = features(t, MicroState(t, obs['agent_0']).fields())
    g = env_to_graph(obs['agent_0'], env.map_config, max_regions=5)
    x = g.x.numpy()
    np.testing.assert_allclose(ft['x'][0][:, :3], x[:, :3], rtol=0, atol=1e-6)
    np.testing.assert_allclose(ft['x'][0][:, 6:], x[:, 3:], rtol=0, atol=0)
    gf = g.global_features.numpy()[0]
    np.testing.assert_allclose(ft['gf'][0][[0, 1]], gf[[0, 1]], atol=1e-7)
    np.testing.assert_allclose(ft['gf'][0][4:], gf[2:], atol=0)
    np.testing.assert_array_equal(t.edge_index, g.edge_index.numpy())


def test_cap_matches_combat():
    t = MapTable('a_line_4', 3)
    for t0v in range(1, 25):
        for att in range(1, 40):
            ms = MicroState(t, {'territory_troops': np.array([3, att + 1, t0v, 3]),
                                'territory_ownership': np.array([1, 1, -1, -1]),
                                'available_income': np.array([0]), 'turn_number': np.array([0]),
                                'region_control': np.array([1, 0])})
            ft = features(t, ms.fields())
            e = t.edge_id[(1, 2)]
            res, _ = CombatResolver.resolve(att, t0v)
            assert bool(ft['pm'][0, e, NB - 1, 3]) == (res == 'attacker_wins'), (att, t0v)


def _play_passive(name, turns, seed):
    """The learner plays random sequential turns against a passive opponent (no orders).

    Every rejected order must be an attack on a target the learner already captured
    earlier the same turn (SPEC.md §4.5)."""
    rng = np.random.default_rng(seed)
    random.seed(seed)
    env = ParallelRiskEnv(map_name=name, max_turns=100)
    t = MapTable(name, 5)
    obs, _ = env.reset()
    explained = unexplained = total = 0
    for _ in range(turns):
        ms = MicroState(t, obs['agent_0'])
        while not ms.done():
            L = ms.legal()
            idx = np.flatnonzero(L)
            a = int(idx[rng.integers(len(idx))])
            if not ms.apply(a):
                break
        act = ms.env_action()
        before_own = env.game_state['territory_ownership'].copy()
        obs, r, te, tr, info = env.step({'agent_0': act, 'agent_1': {'num_actions': 0,
                                                                        'actions': np.zeros((10, 3), np.int32)}})
        total += len(ms.orders)
        inval = info['agent_0']['invalid_actions']
        if inval:
            # The only rejection a passive opponent allows: an attack executed after an earlier own
            # attack already captured the same target. A captured target v explains at most
            # (attacks on v) - 1 rejections; an uncaptured target explains none.
            after = env.game_state['territory_ownership']
            budget = 0
            for v in set(v for (u, v, c) in ms.orders if u != v and before_own[v] == 1):
                if after[v] == 0:
                    budget += sum(1 for (u2, v2, c2) in ms.orders if u2 != v2 and v2 == v) - 1
            if inval <= budget:
                explained += inval
            else:
                unexplained += inval - budget
        if te['__all__'] or tr['__all__']:
            obs, _ = env.reset()
    return explained, unexplained, total


@pytest.mark.parametrize('name', list(TRAIN_MAPS) + ['grid_30'])
def test_masks_valid_under_shuffle(name):
    explained, unexplained, total = _play_passive(name, 300, 7)
    assert total > 0
    assert unexplained == 0


def test_forced_end_after_K():
    t = MapTable('simple_6', 3)
    env = ParallelRiskEnv(map_name='simple_6')
    obs, _ = env.reset()
    ms = MicroState(t, obs['agent_0'])
    n = 0
    while not ms.done():
        L = ms.legal()
        a = int(np.flatnonzero(L[:-1])[0]) if L[:-1].any() else t.STOP
        if not ms.apply(a):
            break
        n += 1
    assert n == K and ms.done()
    act = ms.env_action()
    assert act['num_actions'] == K and act['actions'].shape == (10, 3)


def test_deploys_not_available_for_moves():
    t = MapTable('a_line_4', 3)
    obs = {'territory_troops': np.array([1, 1, 3, 3]), 'territory_ownership': np.array([1, 1, -1, -1]),
           'available_income': np.array([7]), 'turn_number': np.array([0]), 'region_control': np.array([1, 0])}
    ms = MicroState(t, obs)
    ms.apply(t.deploy_index(1, NB))       # deploy all 7 on node 1
    L = ms.legal()
    assert not L[:t.DEP0].any()           # 1-troop sources cannot move even after the deploy
    assert not L[t.DEP0:t.STOP].any()     # no income left
    assert L[t.STOP]
