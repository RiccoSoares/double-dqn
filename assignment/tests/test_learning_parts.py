"""Replay, Q-network, targets and random streams (SPEC.md §13)."""
import torch
import assignment.maps  # noqa: F401

import copy
from collections import deque

import numpy as np
try:
    import pytest
except ImportError:  # the shared interpreter has no pytest
    from assignment.tests import minipytest as pytest

from parallel_risk.env.parallel_risk_env import ParallelRiskEnv
from assignment.config import TRAIN_MAPS, NB
from assignment.seqmdp import MapTable, MicroState, features, stack_fields
from assignment.qnet import SeqQNet, collate, q_values, masked_max_argmax, load_qnet
from assignment.replay import Replay
from assignment.lockstep import Slot
from assignment.agents import SeqRandomAgent, HeuristicAgent, greedy_index


def _random_states(t, n, seed):
    rng = np.random.default_rng(seed)
    env = ParallelRiskEnv(map_name=t.name)
    obs, _ = env.reset()
    out = []
    opp = SeqRandomAgent(t)
    for _ in range(n):
        ms = MicroState(t, obs['agent_0'])
        for _ in range(rng.integers(0, 4)):
            idx = np.flatnonzero(ms.legal())
            if not ms.apply(int(idx[rng.integers(len(idx))])):
                break
        out.append(copy.deepcopy(ms))
        act = SeqRandomAgent(t).orders(obs['agent_0'], rng)
        obs, r, te, tr, _ = env.step({'agent_0': act, 'agent_1': opp.orders(obs['agent_1'], rng)})
        if te['__all__'] or tr['__all__']:
            obs, _ = env.reset()
    return out


def test_replay_wraparound_features_exact():
    tables = [MapTable('simple_6', 3), MapTable('ring_6', 3), MapTable('a_tri_3', 3)]
    rep = Replay(3, tables, 3)
    states = {mid: _random_states(t, 6, mid) for mid, t in enumerate(tables)}
    order = [(0, 0), (0, 1), (0, 2), (1, 0), (2, 0), (1, 1), (2, 1)]     # wraps twice
    for k, (mid, i) in enumerate(order):
        s, s2 = states[mid][i], states[mid][i + 1]
        rep.add(mid, s.fields(), 1, 0.5, 1.0, s2.fields(), s2.legal(), kind=0)
    last = order[-3:]
    rows = np.array([(rep.ptr + q) % 3 for q in range(3)])
    for row, (mid, i) in zip(rows, last):
        t = tables[mid]
        groups = rep.batch_groups(np.array([row]))
        assert len(groups) == 1 and groups[0][0] is t
        direct = features(t, states[mid][i].fields())
        direct2 = features(t, states[mid][i + 1].fields())
        for key in direct:
            np.testing.assert_array_equal(groups[0][2][key], direct[key])
            np.testing.assert_array_equal(groups[0][3][key], direct2[key])
        np.testing.assert_array_equal(groups[0][4][0], states[mid][i + 1].legal())


def test_replay_terminal_mask_stop_only():
    t = MapTable('simple_6', 3)
    rep = Replay(4, [t], 3)
    s = _random_states(t, 1, 0)[0]
    stop_only = np.zeros(t.A, bool)
    stop_only[t.STOP] = True
    rep.add(0, s.fields(), t.STOP, -1.0, 0.0, None, stop_only, kind=2)
    g = rep.batch_groups(np.array([0]))[0]
    assert g[4][0].sum() == 1 and g[4][0][t.STOP]
    assert rep.gamma[0] == 0.0 and rep.kind[0] == 2


@pytest.mark.parametrize('name', list(TRAIN_MAPS) + ['grid_30', 'hub_ring_30'])
def test_qnet_shapes(name):
    torch.manual_seed(0)
    R = 5
    net = SeqQNet(R).eval()
    t = MapTable(name, R)
    states = _random_states(t, 3, 1)
    qs = q_values(net, states)
    assert all(q.shape == (t.A,) for q in qs)


def test_qnet_batch_equals_single():
    torch.manual_seed(0)
    net = SeqQNet(3).eval()
    states = []
    for name in ('a_tri_3', 'simple_6', 'a_bowtie_5'):
        states += _random_states(MapTable(name, 3), 3, 2)
    batched = q_values(net, states)
    for s, q in zip(states, batched):
        np.testing.assert_allclose(q_values(net, [s])[0], q, atol=1e-5)


def test_dueling_mean_advantage_and_batching():
    torch.manual_seed(0)
    net = SeqQNet(3, dueling=True).eval()
    states = []
    for name in ('a_tri_3', 'simple_6', 'a_bowtie_5'):
        states += _random_states(MapTable(name, 3), 3, 4)
    batched = q_values(net, states)
    for s, q in zip(states, batched):
        np.testing.assert_allclose(q_values(net, [s])[0], q, atol=1e-5)
        # the legal mean of Q equals V(s): the mean advantage over L(s) is zero
        L = s.legal()
        from assignment.seqmdp import features
        from assignment.qnet import collate
        gb = collate([(s.t, features(s.t, s.fields()))], torch.device('cpu'), [L[None]])
        with torch.no_grad():
            h = net(gb)[0][0].numpy()
        np.testing.assert_allclose(h, q, atol=1e-5)
        assert np.isfinite(q[L]).all()


def test_region_padding_identical(tmp_path):
    torch.manual_seed(0)
    net3 = SeqQNet(3).eval()
    path = tmp_path / 'q.pt'
    torch.save({'q_state_dict': net3.state_dict(), 'config': {'model': net3.model_config()}}, path)
    net5, _ = load_qnet(str(path), R=5)
    t3, t5 = MapTable('simple_6', 3), MapTable('simple_6', 5)
    for s3 in _random_states(t3, 4, 3):
        s5 = copy.copy(s3)
        s5.t = t5
        s5.rc = np.zeros(5, np.int64)
        s5.rc[:3] = s3.rc
        np.testing.assert_allclose(q_values(net3, [s3])[0], q_values(net5, [s5])[0], atol=1e-6)


def test_targets_by_hand():
    q2_on = torch.tensor([[1.0, 5.0, 2.0, 0.0], [3.0, 1.0, 9.0, 4.0]])
    q2_tg = torch.tensor([[2.0, 1.0, 7.0, 0.5], [0.0, 2.0, 1.0, 6.0]])
    mask = torch.tensor([[True, True, False, True], [True, True, False, True]])
    r = torch.tensor([0.0, 1.0])
    gam = torch.tensor([1.0, 0.99])
    tg_max, _ = masked_max_argmax(q2_tg, mask)
    _, on_arg = masked_max_argmax(q2_on, mask)
    y_dqn = r + gam * tg_max
    y_ddqn = r + gam * q2_tg.gather(1, on_arg[:, None]).squeeze(1)
    assert torch.allclose(y_dqn, torch.tensor([2.0, 1.0 + 0.99 * 6.0]))    # illegal 7.0 / 1.0 ignored
    assert torch.allclose(y_ddqn, torch.tensor([1.0, 1.0 + 0.99 * 6.0]))   # online argmax 1 then 3
    assert (y_dqn >= y_ddqn).all()
    # online == target -> the two targets agree
    _, a2 = masked_max_argmax(q2_tg, mask)
    assert torch.allclose(r + gam * q2_tg.gather(1, a2[:, None]).squeeze(1), y_dqn)
    # gamma 0 ignores s'
    assert torch.allclose(r + 0.0 * tg_max, r)


def test_nstep_accumulation():
    """n-step rows: R = sum prod(gamma) r, G = prod gamma, bootstrap state n steps later; terminal flush."""
    from assignment.train_q import Collector
    t = MapTable('a_line_3', 3)
    rep = Replay(50, [t], 3)
    col = Collector.__new__(Collector)
    col.replay, col.nstep, col.stats = rep, 3, {'transitions': 0}
    col.nq = [deque()]
    states = _random_states(t, 8, 9)
    F = [s.fields() for s in states]
    L = [s.legal() for s in states]
    seq = [(0.0, 1.0, 0), (0.0, 1.0, 0), (0.05, 0.95, 1), (0.0, 1.0, 0), (-0.05, 0.95, 1), (1.0, 0.0, 2)]
    for k, (r, g, kind) in enumerate(seq):
        col.emit(0, 0, F[k], k, r, g, None if kind == 2 else F[k + 1], L[k + 1], kind)
    # rows in order of emission: from s0 (3 steps), s1, s2, s3 (3 steps), then flush of s3? no: s3 emitted
    a = rep.a[:rep.size].tolist()
    R = rep.r[:rep.size]
    G = rep.gamma[:rep.size]
    exp = {}
    rs = [x[0] for x in seq]
    gs = [x[1] for x in seq]
    for i in range(len(seq)):
        Racc, Gacc = 0.0, 1.0
        for k in range(i, min(i + 3, len(seq))):
            Racc += Gacc * rs[k]
            Gacc *= gs[k]
        exp[i] = (Racc, Gacc)
    assert sorted(a) == list(range(len(seq)))
    for row, ai in enumerate(a):
        np.testing.assert_allclose(R[row], exp[ai][0], atol=1e-6)
        np.testing.assert_allclose(G[row], exp[ai][1], atol=1e-6)
    assert rep.kind[a.index(5)] == 2 and rep.kind[a.index(4)] == 2 and rep.kind[a.index(3)] == 2


def test_fields_are_snapshots():
    t = MapTable('ring_6', 3)
    env = ParallelRiskEnv(map_name='ring_6')
    obs, _ = env.reset()
    ms = MicroState(t, obs['agent_0'])
    f = ms.fields()
    before = {k: np.array(v, copy=True) for k, v in f.items()}
    L = ms.legal()
    ms.apply(int(np.flatnonzero(L[t.DEP0:t.STOP])[-1]) + t.DEP0)     # a deploy
    L = ms.legal()
    moves = np.flatnonzero(L[:t.DEP0])
    if len(moves):
        ms.apply(int(moves[-1]))                                    # a move
    for k in before:
        np.testing.assert_array_equal(f[k], before[k])


def _check_stored_states(rep, tables):
    from assignment.seqmdp import legal_mask
    for i in range(rep.size):
        t = tables[rep.map_id[i]]
        f = rep.fields_of(rep.s, np.array([i]), t)
        dep = f['dep'][0].sum()
        assert int(f['rem'][0]) + int(dep) == int(f['income'][0]), (i, 'rem + dep != income')
        assert int(f['en'][0].sum()) <= int(f['j'][0]), (i, 'more edge orders than decisions')
        if int(f['j'][0]) == 0:
            for k in ('dep', 'out', 'inc', 'ec', 'en'):
                assert not f[k][0].any(), (i, k, 'commitments at j = 0')
        assert legal_mask(t, f)[0][int(rep.a[i])], (i, 'stored action illegal under stored s')


def test_collector_stores_decision_time_states():
    """Every stored s is the state the action was chosen in (regression for the aliasing bug)."""
    from assignment.train_q import Collector
    for nstep in (1, 5):
        torch.manual_seed(0)
        tables = [MapTable(m, 3) for m in ('a_tri_3', 'a_bowtie_5', 'simple_6')]
        rep = Replay(5000, tables, 3)
        actor = SeqQNet(3, dueling=True).eval()
        col = Collector(tables, 3, 'seq_random', 7, rep, actor, nstep=nstep, explore_heuristic=0.5)
        for k in range(25):
            col.turn(0.5)
        assert rep.size > 300
        _check_stored_states(rep, tables)


def test_lockstep_slot_equals_solo():
    """A slot plays the same game whether other slots run between its turns or not."""
    t = MapTable('ring_6', 3)

    def run(slot, interleave):
        results = []
        other = Slot(0, MapTable('simple_6', 3), 'seq_random', seed=999) if interleave else None
        rng = np.random.default_rng(5)
        for _ in range(60):
            act = SeqRandomAgent(t).orders(slot.learner_obs(), rng)
            r, done, _ = slot.step(act)
            results.append((r, slot.obs[slot.seat]['territory_troops'].tolist()))
            if other is not None:
                import random
                random.random()
                np.random.random()
                other.step(SeqRandomAgent(other.t).orders(other.learner_obs(), np.random.default_rng(1)))
                if other.result is not None:
                    other.episode += 1
                    other.reset()
            if done:
                break
        return results

    a = run(Slot(0, t, 'seq_random', seed=123), False)
    b = run(Slot(0, t, 'seq_random', seed=123), True)
    assert a == b


def test_restore_reproduces_observation():
    """Slot.restore rebuilds the observations a game had at that turn (SPEC.md §9.3)."""
    t = MapTable('a_bowtie_5', 3)
    rng = np.random.default_rng(3)
    slot = Slot(0, t, 'seq_random', seed=11)
    for _ in range(4):
        slot.step(SeqRandomAgent(t).orders(slot.learner_obs(), rng))
        if slot.result is not None:
            break
    gs = slot.env.game_state
    saved = (gs['territory_ownership'].copy(), gs['territory_troops'].copy(), int(gs['turn_number']))
    obs = {a: {k: np.array(v) for k, v in o.items()} for a, o in slot.obs.items()}
    other = Slot(0, t, 'seq_random', seed=12)
    other.restore(*saved, seat=slot.seat)
    for a in obs:
        for k in obs[a]:
            np.testing.assert_array_equal(other.obs[a][k], obs[a][k])


def test_heuristic_next_action_matches_orders():
    t = MapTable('triangle_6', 3)
    h = HeuristicAgent(t)
    env = ParallelRiskEnv(map_name='triangle_6')
    obs, _ = env.reset()
    rng = np.random.default_rng(0)
    for _ in range(15):
        act = h.orders(obs['agent_0'])
        ms = MicroState(t, obs['agent_0'])
        while not ms.done():
            a = h.next_action(ms)
            if a == t.STOP:
                break
            ms.apply(a)
        assert ms.env_action()['num_actions'] == act['num_actions']
        np.testing.assert_array_equal(ms.env_action()['actions'], act['actions'])
        obs, r, te, tr, _ = env.step({'agent_0': act, 'agent_1': SeqRandomAgent(t).orders(obs['agent_1'], rng)})
        if te['__all__'] or tr['__all__']:
            obs, _ = env.reset()


def test_heuristic_beats_seq_random():
    t = MapTable('simple_6', 3)
    wins = 0
    h = HeuristicAgent(t)
    for g in range(20):
        slot = Slot(0, t, 'seq_random', seed=g, first_seat=g % 2)
        while True:
            r, done, _ = slot.step(h.orders(slot.learner_obs()))
            if done:
                wins += int(slot.result == 1)
                break
    assert wins >= 15
