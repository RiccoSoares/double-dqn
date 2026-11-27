"""Uniform ring-buffer replay of micro-step transitions (SPEC.md §6.3).

Each row stores the fields of s and s' (seqmdp.FIELD_SPECS, padded to NMAX nodes,
EMAX edges, R regions), the map id, the action, the reward, the effective discount
gamma_eff (1 inside a turn, 0.95 across turns, 0 at a terminal) and the legal mask of
s' (what the actor could choose there). Every row is zeroed before it is written, so
no column of an earlier, larger map survives in a row of a smaller one.
"""
import numpy as np

from assignment.seqmdp import FIELD_SPECS, features, legal_mask


class Replay:
    def __init__(self, capacity, tables, R):
        """tables: list of MapTables indexed by map id."""
        self.capacity = int(capacity)
        self.tables = tables
        self.NMAX = max(t.n for t in tables)
        self.EMAX = max(t.E for t in tables)
        self.AMAX = max(t.A for t in tables)
        self.R = R
        widths = {'n': self.NMAX, 'e': self.EMAX, 's': None, 'r': R}
        C = self.capacity
        self.s, self.s2 = {}, {}
        for name, (kind, dtype) in FIELD_SPECS.items():
            shape = (C,) if widths[kind] is None else (C, widths[kind])
            self.s[name] = np.zeros(shape, dtype=dtype)
            self.s2[name] = np.zeros(shape, dtype=dtype)
        self.map_id = np.zeros(C, np.uint8)
        self.a = np.zeros(C, np.int16)
        self.r = np.zeros(C, np.float32)
        self.gamma = np.zeros(C, np.float32)
        self.mask2 = np.zeros((C, self.AMAX), dtype=bool)
        self.kind = np.zeros(C, np.int8)        # 0 inside a turn, 1 turn boundary, 2 terminal
        self.ptr = 0
        self.size = 0
        self.added = 0

    @staticmethod
    def _write(store, i, fields):
        for name, arr in store.items():
            row = arr[i]
            if np.ndim(row) == 0:
                arr[i] = 0
                arr[i] = np.asarray(fields[name]).reshape(-1)[0]
            else:
                row[:] = 0
                v = np.asarray(fields[name]).reshape(-1)
                row[:len(v)] = v

    def add(self, map_id, s_fields, a, r, gamma, s2_fields, mask2, kind):
        """s_fields / s2_fields: field dicts of ONE micro-state (batch axis of 1 or none); s2 may be None."""
        i = self.ptr
        self._write(self.s, i, s_fields)
        if s2_fields is None:
            for arr in self.s2.values():
                arr[i] = 0
        else:
            self._write(self.s2, i, s2_fields)
        self.map_id[i] = map_id
        self.a[i] = a
        self.r[i] = r
        self.gamma[i] = gamma
        self.mask2[i] = False
        self.mask2[i, :len(mask2)] = mask2
        self.kind[i] = kind
        self.ptr = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        self.added += 1

    def sample(self, batch_size, rng):
        return rng.integers(0, self.size, size=batch_size)

    def fields_of(self, store, idx, t):
        """Field dict of rows idx, sliced to map t's widths."""
        out = {}
        for name, (kind, _) in FIELD_SPECS.items():
            arr = store[name][idx]
            if kind == 'n':
                arr = arr[:, :t.n]
            elif kind == 'e':
                arr = arr[:, :t.E]
            out[name] = arr
        return out

    def batch_groups(self, idx):
        """Group rows by map: list of (table, rows, s-features, s2-features, mask2 [b, A_t], mask1 [b, A_t]).

        mask1 = L(s), recomputed from the stored fields (a pure function of them)."""
        groups = []
        mids = self.map_id[idx]
        for mid in np.unique(mids):
            rows = idx[mids == mid]
            t = self.tables[mid]
            f1 = self.fields_of(self.s, rows, t)
            fs = features(t, f1)
            fs2 = features(t, self.fields_of(self.s2, rows, t))
            groups.append((t, rows, fs, fs2, self.mask2[rows, :t.A], legal_mask(t, f1)))
        return groups
