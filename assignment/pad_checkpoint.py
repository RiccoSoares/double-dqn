"""Write an R=5 copy of a PPO checkpoint trained at R=3 (SPEC.md §8.3).

    python -m assignment.pad_checkpoint IN.pt OUT.pt

The round-robin 'policy' type sizes GCNPolicy from the saved weights, so a copy whose
input projections are zero-padded to 5 region columns plays grid_30 (5 regions) while
behaving exactly like the original on maps with at most 3 regions.
"""
import torch
import assignment.maps  # noqa: F401

import sys

from parallel_risk.models.gnn_gcn import GCNPolicy
from parallel_risk.training.mcts_gnn.checkpoint_utils import load_state_dict_with_region_padding
from assignment.config import R_PAD


def _plain(x):
    """Plain python types (torch.load(weights_only=True) refuses numpy scalars)."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if hasattr(x, 'item') and not torch.is_tensor(x):
        return x.item()
    return x


def pad(src, dst, R=R_PAD):
    ckpt = torch.load(src, map_location='cpu', weights_only=False)
    sd = ckpt['policy_state_dict']
    cfg = ckpt['config']
    K = int(cfg['env'].get('action_budget', 5))
    net = GCNPolicy(node_features_dim=3 + R, global_features_dim=2 + R,
                    hidden_dim=cfg['model'].get('hidden_dim', 128), num_layers=cfg['model'].get('num_layers', 3),
                    action_budget=K, max_troops=20, dropout=0.0)
    load_state_dict_with_region_padding(net, sd)
    out = {'iteration': int(ckpt.get('iteration', -1)), 'policy_state_dict': net.state_dict(),
           'config': _plain(cfg), 'source': str(src), 'padded_regions': int(R)}
    torch.save(out, dst)
    torch.load(dst, map_location='cpu', weights_only=True)    # must load the way GNNAgent loads it
    return dst


if __name__ == '__main__':
    pad(sys.argv[1], sys.argv[2])
    print('wrote', sys.argv[2])
