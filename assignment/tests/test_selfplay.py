"""Fine-tune from a checkpoint and self-play against a pool of frozen snapshots (assignment/SELFPLAY.md).

- --init-ckpt loads the checkpoint's Q weights into online, target and actor (first checkpoint = init);
- a pool opponent plays from its own seat: its orders use its own territories, and it beats a passive learner;
- pool_orders (batched by snapshot) chooses exactly what PoolOpponent.orders chooses, slot by slot;
- a slot's pool games do not depend on the slots next to it;
- train_q --opponent pool adds a snapshot every --pool-every transitions and saves it in RUN/pool.
"""
import torch
import assignment.maps  # noqa: F401

import json
from pathlib import Path

import numpy as np

from assignment.config import R_TRAIN
from assignment.seqmdp import MapTable
from assignment.qnet import SeqQNet, load_qnet
from assignment.lockstep import Slot, SnapshotPool, PoolOpponent, pool_orders, SEATS
from assignment.agents import SeqRandomAgent

MODELS = Path(__file__).resolve().parents[1] / 'results' / 'models' / 'q'


def _pool(eps=0.05, seeds=(0, 1)):
    """A pool of random-weight nets (one per seed)."""
    nets = []
    for s in seeds:
        torch.manual_seed(s)
        nets.append(SeqQNet(R_TRAIN).eval())
    pool = SnapshotPool(nets[0].model_config(), epsilon=eps)
    for k, n in enumerate(nets):
        pool.add(n.state_dict(), k)
    return pool


def _trained_pool(eps=0.05):
    net, _ = load_qnet(str(MODELS / 'ddqn_s1.pt'))
    pool = SnapshotPool(net.model_config(), epsilon=eps)
    pool.add(net.state_dict(), 0)
    return pool


def _same_sd(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k].cpu(), b[k].cpu()) for k in a)


def test_init_ckpt_loads_weights(tmp_path):
    from assignment.train_q import main
    init = MODELS / 'ddqn_s1.pt'
    ck0 = torch.load(init, map_location='cpu', weights_only=True)
    out = tmp_path / 'run'
    main(['--algo', 'ddqn', '--seed', '1', '--out-dir', str(out), '--transitions', '300', '--warmup', '100000',
          '--per-map', '1', '--device', 'cpu', '--init-ckpt', str(init), '--eps-start', '0.05', '--eps-end', '0.05',
          '--log-every', '100'])
    first = torch.load(out / 'checkpoints' / 'q_00000000.pt', map_location='cpu', weights_only=True)
    assert _same_sd(first['q_state_dict'], ck0['q_state_dict'])
    assert _same_sd(first['target_state_dict'], ck0['q_state_dict'])
    # no update during warm-up: the actor played with the init weights the whole time
    final = torch.load(out / 'checkpoints' / 'final.pt', map_location='cpu', weights_only=True)
    assert final['updates'] == 0 and _same_sd(final['q_state_dict'], ck0['q_state_dict'])
    logs = [json.loads(l) for l in (out / 'log.jsonl').read_text().splitlines()]
    assert logs and all(abs(r['eps'] - 0.05) < 1e-12 for r in logs)


def test_pool_opponent_plays_its_own_seat():
    """Every order of the pool opponent starts on a territory of ITS seat, and it beats a passive learner."""
    t = MapTable('simple_6', R_TRAIN)
    pool = _trained_pool(eps=0.0)
    wins = 0
    for g in range(4):
        slot = Slot(0, t, pool, seed=g, first_seat=g % 2)
        assert isinstance(slot.opp, PoolOpponent)
        stop = {'num_actions': 0, 'actions': np.zeros((10, 3), np.int32)}
        while True:
            act = slot.opp.orders(slot.obs[slot.oseat], slot.opp_rng)
            owner = slot.env.game_state['territory_ownership']
            idx = SEATS.index(slot.oseat)
            for u, v, c in act['actions'][:act['num_actions']]:
                assert owner[u] == idx, ('order from a territory the opponent does not own', u, v, c)
                assert c >= 1
            r, done, _ = slot.step(stop, act)
            if done:
                wins += int(slot.result == -1)       # the learner lost
                break
    assert wins >= 3


def test_pool_orders_batched_equal_per_slot():
    t = [MapTable(m, R_TRAIN) for m in ('a_tri_3', 'ring_6', 'simple_6')]
    pool = _pool(eps=0.3, seeds=(0, 1, 2))

    def make():
        return [Slot(k % 3, t[k % 3], pool, seed=[5, k], first_seat=k % 2) for k in range(9)]

    a, b = make(), make()
    assert [s.opp.k for s in a] == [s.opp.k for s in b]
    assert len({s.opp.k for s in a}) > 1
    ra, rb = np.random.default_rng(3), np.random.default_rng(3)
    for _ in range(30):
        acts_a = pool_orders(a)
        acts_b = [s.opp.orders(s.obs[s.oseat], s.opp_rng) for s in b]
        for x, y in zip(acts_a, acts_b):
            assert x['num_actions'] == y['num_actions']
            np.testing.assert_array_equal(x['actions'], y['actions'])
        for sa, sb, oa, ob in zip(a, b, acts_a, acts_b):
            la = SeqRandomAgent(sa.t).orders(sa.learner_obs(), ra)
            lb = SeqRandomAgent(sb.t).orders(sb.learner_obs(), rb)
            _, da, _ = sa.step(la, oa)
            _, db, _ = sb.step(lb, ob)
            assert da == db
            if da:
                for s in (sa, sb):
                    s.episode += 1
                    s.reset()
                assert sa.opp.k == sb.opp.k


def test_pool_slot_equals_solo():
    """Batching groups slots by snapshot; a slot still plays the same game alone or next to others."""
    t = MapTable('ring_6', R_TRAIN)
    pool = _pool(eps=0.2, seeds=(0, 1))

    def run(n_others):
        slots = [Slot(0, t, pool, seed=[9, k], first_seat=k % 2) for k in range(1 + n_others)]
        rng = np.random.default_rng(1)
        trace = []
        for _ in range(40):
            acts = pool_orders(slots)
            s = slots[0]
            r, done, _ = s.step(SeqRandomAgent(t).orders(s.learner_obs(), rng), acts[0])
            trace.append((r, s.opp.k, s.obs[s.seat]['territory_troops'].tolist()))
            for o, act in zip(slots[1:], acts[1:]):
                _, d2, _ = o.step(SeqRandomAgent(t).orders(o.learner_obs(), np.random.default_rng(0)), act)
                if d2:
                    o.episode += 1
                    o.reset()
            if done:
                s.episode += 1
                s.reset()
        return trace

    assert run(0) == run(5)


def test_pool_grows_every_pool_every(tmp_path):
    from assignment.train_q import main
    out = tmp_path / 'sp'
    main(['--algo', 'dqn', '--seed', '2', '--out-dir', str(out), '--transitions', '2500', '--warmup', '500',
          '--batch', '32', '--per-map', '1', '--device', 'cpu', '--opponent', 'pool', '--pool-every', '1000',
          '--pool-eps', '0.1', '--log-every', '500', '--ckpt-every', '100000'])
    res = json.loads((out / 'results.json').read_text())
    added = res['pool_added_at']
    assert len(added) == 3 and added[0] == 0
    per_turn = 8 * 6                         # at most 6 decisions per slot and turn, 8 slots
    for k in (1, 2):
        assert 1000 * k <= added[k] < 1000 * k + per_turn
    files = sorted((out / 'pool').glob('snap_*.pt'))
    assert [f.name for f in files] == ['snap_00.pt', 'snap_01.pt', 'snap_02.pt']
    s0 = torch.load(files[0], map_location='cpu', weights_only=True)['q_state_dict']
    s2 = torch.load(files[2], map_location='cpu', weights_only=True)['q_state_dict']
    first = torch.load(out / 'checkpoints' / 'q_00000000.pt', map_location='cpu', weights_only=True)
    assert _same_sd(s0, first['q_state_dict'])
    assert not _same_sd(s0, s2)              # updates happened between the snapshots
    SnapshotPool._cache.clear()
    loaded = SnapshotPool.from_dir(out / 'pool')
    assert len(loaded) == 3 and loaded.epsilon == 0.1 and loaded.added_at == added
    # the evaluation opponent 'pool:DIR' plays from the saved pool
    slot = Slot(0, MapTable('a_tri_3', R_TRAIN), 'pool:' + str(out / 'pool'), seed=0)
    assert isinstance(slot.opp, PoolOpponent) and slot.opp.pool is loaded
