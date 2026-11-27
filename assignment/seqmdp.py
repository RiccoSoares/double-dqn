"""The sequential micro-step MDP (SPEC.md §4): action tables, troop bins, legal masks,
micro-states and the features the Q-network reads.

A turn is split into micro-steps j = 0..K-1. At each one the agent picks ONE complete
order (move u->v with a troop bin, deploy on u with a bin) or STOP, given the turn-start
observation and the orders it already chose this turn. After STOP or K orders the orders
go to the env together.

Everything below works on *field arrays* (one row per micro-state), so acting, the replay
buffer and the tests share one featuriser and one mask function:

    troops [b,n] int   turn-start troops t0
    own    [b,n] int   +1 own, -1 enemy (agent-relative, as in the observation)
    dep    [b,n] int   troops already deployed on u this turn
    out    [b,n] int   troops already committed out of u (transfers and attacks)
    inc    [b,n] int   troops already committed into v by own moves
    ec     [b,E] int   troops already committed on the directed edge e
    en     [b,E] int   orders already committed on the directed edge e
    income [b]   int   the turn's income (observation's available_income)
    turn   [b]   int   turn number
    rem    [b]   int   income not yet deployed this turn
    j      [b]   int   micro-step index (orders already chosen)
    rc     [b,R] int   region control, zero-padded to R

Action table of a map (fixed): index 4e + (k-1) for the move on directed edge e with
bin k; 4E + 4u + (k-1) for the deploy on u with bin k; 4E + 4n for STOP.
"""
import numpy as np

from parallel_risk.env.map_config import MapRegistry
from assignment.config import K, NB, LOG100

_KS = np.arange(1, NB + 1)                     # bins k = 1..4
_KFRAC = (_KS / NB).astype(np.float32)          # k/4


def bin_counts(X):
    """Troop counts c_k(X) = ceil(k X / 4) = (k X + 3) // 4 and their validity, for every bin k.

    X: int array of any shape (troops available). Returns (counts [..., 4], valid [..., 4]).
    A bin is valid if its count is >= 1 and differs from the next bin's count (on a tie the
    larger k is kept), so two legal actions never send the same order.
    """
    X = np.asarray(X, dtype=np.int64)
    c = (X[..., None] * _KS + (NB - 1)) // NB
    valid = c >= 1
    valid[..., :-1] &= c[..., :-1] < c[..., 1:]
    return c, valid


class MapTable:
    """Static per-map structures. Keep ONE instance per map per process."""

    def __init__(self, name, R):
        cfg = MapRegistry.get(name)
        self.name, self.cfg, self.R = name, cfg, R
        self.n = n = cfg.n_territories
        self.n_regions = len(cfg.regions)
        if self.n_regions > R:
            raise ValueError(f'map {name} has {self.n_regions} regions > R={R}')
        adj = np.asarray(cfg.adjacency_matrix)
        src, dst = np.nonzero(adj == 1)          # row-major, the order of graph_wrapper's edge_index
        self.src = src.astype(np.int64)
        self.dst = dst.astype(np.int64)
        self.E = E = len(self.src)
        self.edge_index = np.stack([self.src, self.dst])
        self.edge_id = {(int(u), int(v)): e for e, (u, v) in enumerate(zip(self.src, self.dst))}
        self.A = NB * E + NB * n + 1
        self.STOP = self.A - 1
        self.DEP0 = NB * E
        # Node feature template [n, 6 + R]: column 2 = degree / n, columns 6.. = region multi-hot.
        x = np.zeros((n, 6 + R), dtype=np.float32)
        x[:, 2] = adj.sum(axis=1) / n
        for r, terr in enumerate(cfg.regions.values()):
            x[terr, 6 + r] = 1.0
        self.x_template = x
        self.adjacency_sets = cfg.adjacency_sets

    # ------------------------------------------------------------------ action indices
    def decode(self, a):
        """Action index -> ('move', e, u, v, k) | ('deploy', u, k) | ('stop',)."""
        a = int(a)
        if a == self.STOP:
            return ('stop',)
        if a < self.DEP0:
            e, b = divmod(a, NB)
            return ('move', e, int(self.src[e]), int(self.dst[e]), b + 1)
        u, b = divmod(a - self.DEP0, NB)
        return ('deploy', u, b + 1)

    def move_index(self, e, k):
        return NB * e + (k - 1)

    def deploy_index(self, u, k):
        return self.DEP0 + NB * u + (k - 1)


# ---------------------------------------------------------------------- field arrays

FIELD_SPECS = {   # name -> (per-node | per-edge | scalar | region, dtype)
    'troops': ('n', np.int16), 'own': ('n', np.int8), 'dep': ('n', np.int16), 'out': ('n', np.int16),
    'inc': ('n', np.int16), 'ec': ('e', np.int16), 'en': ('e', np.int8), 'income': ('s', np.int16),
    'turn': ('s', np.int16), 'rem': ('s', np.int16), 'j': ('s', np.int8), 'rc': ('r', np.int8),
}


class MicroState:
    """The learner's micro-state inside one turn, built from its turn-start observation."""

    __slots__ = ('t', 'troops', 'own', 'dep', 'out', 'inc', 'ec', 'en', 'income', 'turn', 'rem', 'j',
                 'rc', 'orders')

    def __init__(self, table, obs):
        n, E = table.n, table.E
        self.t = table
        self.troops = np.asarray(obs['territory_troops'], dtype=np.int64).copy()
        self.own = np.asarray(obs['territory_ownership'], dtype=np.int64).copy()
        self.income = int(obs['available_income'][0])
        self.turn = int(obs['turn_number'][0])
        rc = np.zeros(table.R, dtype=np.int64)
        rc[:table.n_regions] = obs['region_control']
        self.rc = rc
        self.dep = np.zeros(n, np.int64)
        self.out = np.zeros(n, np.int64)
        self.inc = np.zeros(n, np.int64)
        self.ec = np.zeros(E, np.int64)
        self.en = np.zeros(E, np.int64)
        self.rem = self.income
        self.j = 0
        self.orders = []

    def fields(self):
        """This micro-state as a dict of field arrays with a leading batch axis of 1.

        COPIES, never views: apply() changes dep/out/inc/ec/en in place, and the replay buffer
        writes a transition's s only after the action (or the whole turn, with n-step) was applied.
        Before commit b3adc9e this returned views, so the stored s already contained the action's effects
        (found by the code review; every run before that commit trained on corrupted states)."""
        return {'troops': self.troops[None].copy(), 'own': self.own[None].copy(), 'dep': self.dep[None].copy(),
                'out': self.out[None].copy(), 'inc': self.inc[None].copy(), 'ec': self.ec[None].copy(),
                'en': self.en[None].copy(), 'income': np.array([self.income]), 'turn': np.array([self.turn]),
                'rem': np.array([self.rem]), 'j': np.array([self.j]), 'rc': self.rc[None].copy()}

    def legal(self):
        return legal_mask(self.t, self.fields())[0]

    def apply(self, a):
        """Apply action index a. Returns False for STOP (the turn ends), True otherwise."""
        t = self.t
        kind = t.decode(a)
        if kind[0] == 'stop':
            return False
        if kind[0] == 'move':
            _, e, u, v, k = kind
            avail = max(0, int(self.troops[u]) - 1 - int(self.out[u]))
            c = (k * avail + NB - 1) // NB
            self.out[u] += c
            self.inc[v] += c
            self.ec[e] += c
            self.en[e] += 1
        else:
            _, u, k = kind
            c = (k * self.rem + NB - 1) // NB
            v = u
            self.dep[u] += c
            self.rem -= c
        self.orders.append((u, v, c))
        self.j += 1
        return True

    def done(self):
        """True once K orders are chosen (the turn ends without a decision at j = K)."""
        return self.j >= K

    def env_action(self, rows=10):
        """The env action dict for the chosen orders."""
        arr = np.zeros((rows, 3), dtype=np.int32)
        if self.orders:
            arr[:len(self.orders)] = self.orders
        return {'num_actions': len(self.orders), 'actions': arr}


def stack_fields(states):
    """Stack MicroStates of ONE map into field arrays [b, ...]."""
    return {
        'troops': np.stack([s.troops for s in states]), 'own': np.stack([s.own for s in states]),
        'dep': np.stack([s.dep for s in states]), 'out': np.stack([s.out for s in states]),
        'inc': np.stack([s.inc for s in states]), 'ec': np.stack([s.ec for s in states]),
        'en': np.stack([s.en for s in states]),
        'income': np.array([s.income for s in states]), 'turn': np.array([s.turn for s in states]),
        'rem': np.array([s.rem for s in states]), 'j': np.array([s.j for s in states]),
        'rc': np.stack([s.rc for s in states]),
    }


# ---------------------------------------------------------------------- masks and features

def _avail(f):
    troops, own, out = (np.asarray(f[k], dtype=np.int64) for k in ('troops', 'own', 'out'))
    return np.where(own == 1, np.maximum(0, troops - 1 - out), 0)


def legal_mask(t, f):
    """Legal actions L(s) [b, A] (SPEC.md §4.4).

    move (u->v, k): u owned, A_u = t0[u] - 1 - out[u] >= 1, k valid for A_u (v: any neighbour).
    deploy (u, k): u owned, rem >= 1, k valid for rem.  STOP: always.
    Deploys of this turn never count as available troops for moves (the shuffle may run them later).
    """
    b = len(f['rem'])
    avail = _avail(f)
    own = np.asarray(f['own'])
    _, vm = bin_counts(avail[:, t.src])                           # [b, E, 4]
    _, vd = bin_counts(np.asarray(f['rem'], dtype=np.int64))      # [b, 4]
    mask = np.zeros((b, t.A), dtype=bool)
    mask[:, :t.DEP0] = vm.reshape(b, -1)
    mask[:, t.DEP0:t.STOP] = ((own == 1)[:, :, None] & vd[:, None, :]).reshape(b, -1)
    mask[:, t.STOP] = True
    return mask


def _ell(x):
    return (np.log1p(np.asarray(x, dtype=np.float64)) / LOG100).astype(np.float32)


def features(t, f):
    """Network inputs for b micro-states of map t (SPEC.md §5.1).

    Returns dict of float32 arrays:
      x  [b, n, 6+R]  ell(t0), own, degree/n, ell(dep), ell(out), ell(inc), region multi-hot
      gf [b, 4+R]     income/20, turn/100, rem/20, j/K, region control
      ef [b, E, 2]    ell(c_uv), n_uv/K
      pm [b, E, 4, 4] per move bin: k/4, ell(c), ell(c) - ell(t0[v]), cap
      pd [b, n, 4, 4] per deploy bin: k/4, ell(c), 0, 0
    Region columns come last in x and gf, so zero-padding R at load appends exactly them.
    """
    b = len(f['rem'])
    n, E, R = t.n, t.E, t.R
    troops = np.asarray(f['troops'], dtype=np.int64)
    own = np.asarray(f['own'], dtype=np.int64)
    x = np.broadcast_to(t.x_template, (b, n, 6 + R)).copy()
    x[:, :, 0] = _ell(troops)
    x[:, :, 1] = own
    x[:, :, 3] = _ell(f['dep'])
    x[:, :, 4] = _ell(f['out'])
    x[:, :, 5] = _ell(f['inc'])
    gf = np.zeros((b, 4 + R), dtype=np.float32)
    gf[:, 0] = np.asarray(f['income'], dtype=np.float32) / 20.0
    gf[:, 1] = np.asarray(f['turn'], dtype=np.float32) / 100.0
    gf[:, 2] = np.asarray(f['rem'], dtype=np.float32) / 20.0
    gf[:, 3] = np.asarray(f['j'], dtype=np.float32) / K
    gf[:, 4:] = np.asarray(f['rc'], dtype=np.float32)[:, :R]
    ef = np.stack([_ell(f['ec']), np.asarray(f['en'], dtype=np.float32) / K], axis=-1)
    # move bins
    avail = _avail(f)
    cm, _ = bin_counts(avail[:, t.src])                            # [b, E, 4]
    tv = troops[:, t.dst][..., None]                               # defenders at turn start
    enemy = (own[:, t.dst] == -1)[..., None]
    # The defender loses int(0.7 * a) (combat.py); the same float expression as the env.
    cap = (enemy & ((cm * 0.7).astype(np.int64) >= tv) & (cm >= 1)).astype(np.float32)
    lcm = _ell(cm)
    pm = np.stack([np.broadcast_to(_KFRAC, cm.shape), lcm, lcm - _ell(tv), cap], axis=-1).astype(np.float32)
    # deploy bins
    cd, _ = bin_counts(np.asarray(f['rem'], dtype=np.int64))       # [b, 4]
    lcd = _ell(cd)
    pd1 = np.stack([np.broadcast_to(_KFRAC, cd.shape), lcd, np.zeros_like(lcd), np.zeros_like(lcd)], axis=-1)
    pd = np.broadcast_to(pd1[:, None], (b, n, NB, 4)).astype(np.float32)
    return {'x': x, 'gf': gf, 'ef': ef, 'pm': pm, 'pd': pd}
