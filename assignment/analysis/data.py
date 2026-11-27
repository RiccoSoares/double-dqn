"""Load run outputs for the analysis (SPEC.md §9.4, §9.5).

A Q run directory holds config.json, log.jsonl (training progress, per-batch target diagnostics),
checkpoints/ and eval/<checkpoint>.json (+ .dec.npy) written by assignment.eval_runs.
"""
import json
import re
from pathlib import Path

import numpy as np

from assignment.config import TRAIN_MAPS


def run_info(run):
    run = Path(run)
    cfg = json.loads((run / 'config.json').read_text())
    return {'dir': run, 'algo': cfg['algo'], 'seed': int(cfg['seed']), 'cfg': cfg}


def load_log(run):
    return [json.loads(l) for l in open(Path(run) / 'log.jsonl', encoding='utf-8')]


def load_evals(run):
    """List of eval dicts sorted by transitions (final last, with its transitions)."""
    out = []
    for p in sorted((Path(run) / 'eval').glob('*.json')):
        d = json.loads(p.read_text())
        d['name'] = p.stem
        out.append(d)
    out.sort(key=lambda d: (d['transitions'] if d['transitions'] is not None else 10 ** 12, d['name'] == 'final'))
    # drop a periodic checkpoint that duplicates the final one's step (eval_runs already skips it)
    final = next((d for d in out if d['name'] == 'final'), None)
    if final is not None:
        out = [d for d in out if d['name'] == 'final' or d.get('updates') != final.get('updates')]
    return out


def load_decisions(run, name='final'):
    """Per-decision rows of a checkpoint's seq_random games:
    map_id, game, turn, j, maxq, q2, qstop, n_legal, kind, bin, count, G_t."""
    p = Path(run) / 'eval' / f'{name}.dec.npy'
    return np.load(p) if p.exists() else None


def curve(evals, opponent='seq_random', key='Delta', map_name='_mean'):
    xs, ys = [], []
    for d in evals:
        s = d['opponents'].get(opponent)
        if s is None or map_name not in s:
            continue
        xs.append(d['transitions'])
        ys.append(s[map_name][key])
    return np.array(xs), np.array(ys)


def by_algo(runs):
    groups = {}
    for r in runs:
        info = run_info(r)
        groups.setdefault(info['algo'], []).append(info)
    for v in groups.values():
        v.sort(key=lambda i: i['seed'])
    return groups


def final_eval(run):
    p = Path(run) / 'eval' / 'final.json'
    return json.loads(p.read_text()) if p.exists() else None


MAPS = list(TRAIN_MAPS)
