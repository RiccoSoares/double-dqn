"""The sequential Q-network (SPEC.md §5) and the batching around it.

SeqQNet reuses GCNPolicy's trunk (input_proj, 3 x GCNConv/LayerNorm/residual,
global_proj, value_head) with action_budget=0 and adds count-aware order heads:

  move u->v, bin k, count c:  Q = w_m . ReLU(W_m [h_u | h_v | g | e_uv] + b_m + P_m phi) + b'_m
  deploy u, bin k, count c:   Q = w_d . ReLU(W_d [h_u | g] + b_d + P_d phi) + b'_d
  STOP:                       Q = value_head(LayerNorm([mean_pool(h) | g]))

Output per graph: [moves 4E | deploys 4n | STOP], the action table of seqmdp.MapTable.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool

from parallel_risk.models.gnn_gcn import GCNPolicy
from parallel_risk.training.mcts_gnn.checkpoint_utils import load_state_dict_with_region_padding
from assignment.config import NB
from assignment.seqmdp import features, stack_fields, legal_mask

NEG = -1e9


class SeqQNet(GCNPolicy):
    def __init__(self, R, hidden_dim=128, num_layers=3, dueling=False):
        super().__init__(node_features_dim=6 + R, global_features_dim=4 + R, hidden_dim=hidden_dim,
                         num_layers=num_layers, action_budget=0, max_troops=20, dropout=0.0)
        H = hidden_dim
        self.R = R
        self.dueling = bool(dueling)
        if self.dueling:
            # Q(s,a) = V(s) + A(s,a) - mean_{a' in L(s)} A(s,a'); V is the trunk's value_head,
            # STOP gets its own advantage head (Wang et al., 2016).
            self.stop_adv = nn.Sequential(nn.Linear(2 * H, H), nn.ReLU(), nn.Linear(H, 1))
        self.move_l1 = nn.Linear(3 * H + 2, H)
        self.move_phi = nn.Linear(4, H, bias=False)
        self.move_out = nn.Linear(H, 1)
        self.dep_l1 = nn.Linear(2 * H, H)
        self.dep_phi = nn.Linear(4, H, bias=False)
        self.dep_out = nn.Linear(H, 1)

    def model_config(self):
        return {'R': int(self.R), 'hidden_dim': int(self.hidden_dim), 'num_layers': int(self.num_layers),
                'dueling': bool(self.dueling)}

    def forward(self, gb):
        """gb: a batch from collate(). Returns a list of [b_g, A_g] tensors, one per map group."""
        h = F.relu(self.input_proj(gb['x']))
        ei = gb['edge_index']
        for conv, ln in zip(self.conv_layers, self.layer_norms):
            h = F.relu(ln(conv(h, ei))) + h
        g = F.relu(self.global_proj(gb['gf']))
        pooled = global_mean_pool(h, gb['batch'], size=gb['G'])
        vin = self.value_input_norm(torch.cat([pooled, g], -1))
        value = self.value_head(vin).squeeze(-1)
        q_stop = self.stop_adv(vin).squeeze(-1) if self.dueling else value
        zm = self.move_l1(torch.cat([h[ei[0]], h[ei[1]], g[gb['ebatch']], gb['ef']], -1))
        q_move = self.move_out(F.relu(zm[:, None, :] + self.move_phi(gb['pm']))).squeeze(-1)    # [Etot, 4]
        zd = self.dep_l1(torch.cat([h, g[gb['batch']]], -1))
        q_dep = self.dep_out(F.relu(zd[:, None, :] + self.dep_phi(gb['pd']))).squeeze(-1)      # [Ntot, 4]
        out = []
        masks = gb.get('masks')
        for gi, (t, b, n0, e0, g0) in enumerate(gb['groups']):
            q = torch.cat([q_move[e0:e0 + b * t.E].reshape(b, t.E * NB),
                           q_dep[n0:n0 + b * t.n].reshape(b, t.n * NB),
                           q_stop[g0:g0 + b, None]], 1)
            if self.dueling:
                m = masks[gi].float()
                adv_mean = (q * m).sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp(min=1.0)
                q = value[g0:g0 + b, None] + q - adv_mean
            out.append(q)
        return out


def collate(groups, device, masks=None):
    """groups: list of (MapTable, feature dict from seqmdp.features) -> one batch dict of tensors.

    masks: optional list of legal masks [b, A_t] per group (needed by a dueling net)."""
    xs, gfs, efs, pms, pds, eis, batch, ebatch, meta = [], [], [], [], [], [], [], [], []
    n0 = e0 = g0 = 0
    for t, ft in groups:
        b = ft['x'].shape[0]
        if b == 0:
            continue
        xs.append(ft['x'].reshape(b * t.n, -1))
        gfs.append(ft['gf'])
        efs.append(ft['ef'].reshape(b * t.E, 2))
        pms.append(ft['pm'].reshape(b * t.E, NB, 4))
        pds.append(ft['pd'].reshape(b * t.n, NB, 4))
        offs = n0 + np.arange(b) * t.n
        eis.append((t.edge_index[:, None, :] + offs[None, :, None]).reshape(2, -1))
        batch.append(np.repeat(g0 + np.arange(b), t.n))
        ebatch.append(np.repeat(g0 + np.arange(b), t.E))
        meta.append((t, b, n0, e0, g0))
        n0 += b * t.n
        e0 += b * t.E
        g0 += b

    def T(parts, dtype=torch.float32):
        return torch.from_numpy(np.ascontiguousarray(np.concatenate(parts))).to(device=device, dtype=dtype)

    out = {'x': T(xs), 'gf': T(gfs), 'ef': T(efs), 'pm': T(pms), 'pd': T(pds),
           'edge_index': torch.from_numpy(np.concatenate(eis, 1)).to(device),
           'batch': T(batch, torch.long), 'ebatch': T(ebatch, torch.long), 'G': g0, 'groups': meta}
    if masks is not None:
        out['masks'] = [torch.from_numpy(np.ascontiguousarray(m)).to(device)
                        for m, (t, ft) in zip(masks, groups) if ft['x'].shape[0] > 0]
    return out


@torch.no_grad()
def q_values(net, states, device=torch.device('cpu')):
    """Q arrays (numpy, one per MicroState, in input order) for MicroStates of any maps."""
    by_map = {}
    for i, s in enumerate(states):
        by_map.setdefault(id(s.t), (s.t, []))[1].append(i)
    groups, masks, order = [], [], []
    for t, idxs in by_map.values():
        f = stack_fields([states[i] for i in idxs])
        groups.append((t, features(t, f)))
        masks.append(legal_mask(t, f))
        order.extend(idxs)
    qs = net(collate(groups, device, masks))
    out = [None] * len(states)
    k = 0
    for q in qs:
        q = q.float().cpu().numpy()
        for row in q:
            out[order[k]] = row
            k += 1
    return out


def masked_max_argmax(q, mask):
    """Row-wise max and argmax of q [b, A] over the True entries of mask [b, A] (torch)."""
    qm = q.masked_fill(~mask, NEG)
    return qm.max(dim=1)


def build_qnet(model_cfg):
    return SeqQNet(R=model_cfg['R'], hidden_dim=model_cfg.get('hidden_dim', 128),
                   num_layers=model_cfg.get('num_layers', 3), dueling=model_cfg.get('dueling', False))


def load_qnet(path, R=None, which='q_state_dict', device='cpu'):
    """Load a Q checkpoint; with R wider than the trained R, zero-pad the region columns."""
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    cfg = dict(ckpt['config']['model'])
    if R is None:
        R = cfg['R']
    cfg['R'] = R
    net = build_qnet(cfg)
    load_state_dict_with_region_padding(net, ckpt[which])
    net.eval()
    return net.to(device), ckpt
