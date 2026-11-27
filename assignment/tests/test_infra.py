"""Infrastructure (SPEC.md §13, test_infra).

- every checkpoint type the assignment writes loads with weights_only=True;
- the round-robin plug-in plays in spawn workers launched with `python -m`, on a new map
  (a_ring_4) and on the 5-region grid_30, with a random-weight qnet, seq_random, heuristic,
  masked_random and a padded PPO;
- the T5 order counter of assignment/tournament.py changes no game.
"""
import torch
import assignment.maps  # noqa: F401

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _q_ckpt(path, seed=0):
    from assignment.qnet import SeqQNet
    torch.manual_seed(seed)
    net = SeqQNet(3).eval()
    sd = {k: v.detach().clone() for k, v in net.state_dict().items()}
    torch.save({'q_state_dict': sd, 'target_state_dict': sd,
                'config': {'env': {'action_budget': 5, 'max_turns': 100}, 'model': net.model_config()},
                'transitions': 0, 'updates': 0, 'learner_turns': 0, 'episodes': 0}, path)
    return path


def _ppo_ckpt(tmp, name='ppo_s1.pt', seed=1):
    """A random R=3 GCNPolicy in the PPOTrainer layout, padded to R=5 by assignment.pad_checkpoint."""
    from parallel_risk.models.gnn_gcn import GCNPolicy
    from assignment.pad_checkpoint import pad
    torch.manual_seed(seed)
    net = GCNPolicy(node_features_dim=6, global_features_dim=5, hidden_dim=128, num_layers=3,
                    action_budget=5, max_troops=20, dropout=0.0)
    raw_dir = tmp / 'raw'          # a subfolder: make_specs takes every .pt directly in `tmp`, not below it
    raw_dir.mkdir(exist_ok=True)
    raw = raw_dir / name
    torch.save({'iteration': 0, 'policy_state_dict': net.state_dict(),
                'config': {'env': {'action_budget': 5, 'max_turns': 100}, 'model': {'hidden_dim': 128, 'num_layers': 3}}},
               raw)
    return Path(pad(raw, tmp / name))


def test_checkpoints_load_weights_only(tmp_path):
    from assignment.qnet import load_qnet
    q = _q_ckpt(tmp_path / 'dqn_s1.pt')
    torch.load(q, map_location='cpu', weights_only=True)
    net, _ = load_qnet(str(q), R=5)
    assert net.model_config()['R'] == 5
    ppo = _ppo_ckpt(tmp_path)
    ck = torch.load(ppo, map_location='cpu', weights_only=True)
    assert ck['policy_state_dict']['input_proj.weight'].shape[1] == 8      # 3 + R_PAD


def test_order_counter_changes_no_game(tmp_path):
    import experiments.round_robin as rr
    import assignment.tournament as tour
    agents = [{'name': 'dqn_s1', 'type': 'qnet', 'checkpoint': str(_q_ckpt(tmp_path / 'dqn_s1.pt'))},
              {'name': 'ppo_s1', 'type': 'policy', 'checkpoint': str(_ppo_ckpt(tmp_path)), 'deterministic': False},
              {'name': 'heuristic', 'type': 'heuristic'},
              {'name': 'masked_random', 'type': 'masked_random'}]
    jobs = rr.make_jobs(agents, ['simple_6', 'a_bowtie_5'], 2, 1000, 5, 100)
    wrapped = [rr.play_game(j) for j in jobs]
    rr.build_contestant = tour._build                   # the same agents without the counter
    try:
        plain = [rr.play_game(j) for j in jobs]
    finally:
        rr.build_contestant = tour.build_contestant
    for w, p in zip(wrapped, plain):
        assert (w['result'], w['turns']) == (p['result'], p['turns']), (w, p)
        if w['turns'] > 1:
            for side in ('a', 'b'):
                st = w[f'{side}_stats']
                assert st['turns'] == w['turns'] - 1          # every turn but the last
                assert st['decisions'] == st['turns']         # the divisor of round_robin's per-decision means
                assert 0 <= st['rejected'] <= st['orders'] and st['moves'] <= st['orders']


def test_mini_round_robin_spawn(tmp_path):
    q_dir, ppo_dir = tmp_path / 'q', tmp_path / 'ppo'
    q_dir.mkdir()
    ppo_dir.mkdir()
    _q_ckpt(q_dir / 'dqn_s1.pt')
    _ppo_ckpt(ppo_dir, 'ppo_s1.pt')
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONUTF8='1', PYTHONIOENCODING='utf-8')
    spec, out = tmp_path / 'spec.json', tmp_path / 'out'
    subprocess.run([sys.executable, '-m', 'assignment.make_specs', '--q-models', str(q_dir), '--ppo-models',
                    str(ppo_dir), '--out', str(spec)], cwd=ROOT, env=env, check=True, capture_output=True)
    r = subprocess.run([sys.executable, '-m', 'assignment.tournament', '--spec', str(spec),
                        '--maps', 'a_ring_4,simple_6,grid_30', '--games-per-map', '2', '--workers', '2',
                        '--anchor', 'masked_random', '--reference-agent', 'masked_random', '--no-plots',
                        '--output-dir', str(out)], cwd=ROOT, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    rows = [json.loads(x) for x in (out / 'outcomes.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
    assert len(rows) == 10 * 3 * 2                          # 5 agents: 10 pairs, 3 maps, 2 games
    assert {o['map'] for o in rows} == {'a_ring_4', 'simple_6', 'grid_30'}
    totals = {}
    for o in rows:
        for side in ('a', 'b'):
            st = o.get(f'{side}_stats') or {}
            t = totals.setdefault(o[side], {'turns': 0, 'orders': 0, 'moves': 0, 'rejected': 0})
            for k in t:
                t[k] += st.get(k, 0)
    assert set(totals) == {'dqn_s1', 'ppo_s1', 'seq_random', 'heuristic', 'masked_random'}
    for name, t in totals.items():
        # Rejections are legal outcomes here: against a simultaneous opponent an order can lose its
        # source or target before it runs. Only the counts' consistency is checked.
        assert t['turns'] > 0 and 0 <= t['rejected'] <= t['orders'] and t['moves'] <= t['orders'], (name, t)
    assert (out / 'ratings.csv').exists()
