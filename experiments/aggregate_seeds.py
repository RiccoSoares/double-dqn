"""Aggregate replicate runs (different --seed) of one configuration.

Input: N run directories written by experiments/k_sweep_ppo.py — each holds a
results.json — or the results.json paths themselves. Runs are grouped by K;
within a K, eval points are aligned on their iteration numbers (the
intersection, with a warning when the runs disagree) and maps on their names.

For each K, across seeds:

  * the aggregate curve (mean over maps): mean, sd, 95% t-interval, min and
    max per eval point, plus every seed's own curve;
  * the same per size bucket (small 6-12 / medium 16-22 / large 28-30);
  * per map at the final eval point: mean, sd, 95% t-interval, and the
    between-seed sd next to the binomial SE of one evaluation,
    sqrt(p(1-p)/n_eval), so seed variance can be told apart from eval noise;
  * peak iteration and value per seed (EXPERIMENT_LOG §14: a peak at
    iteration 300 vs 500 turned out to be seed-specific);
  * a curve-shape test on the tail: the OLS slope of each seed's aggregate
    over the last --tail-fraction of eval points, the mean slope with its
    95% t-interval, and a verdict — rising / falling / flat or inconclusive.

Intervals are t-based with n_seeds - 1 degrees of freedom, so with two seeds
they are wide by design; a single seed gets no interval. The metric is
whatever the runs recorded — for k_sweep_ppo.py that is wins / games against
MCTS-uniform at the run's --mcts-budget, with draws counting as losses and
the policy always in the agent_0 seat.

Outputs in --output-dir: summary.json, aggregate_curves.csv,
per_map_final.csv, seed_curves.png, per_map_final.png.

Usage:
    PYTHONPATH=. python experiments/aggregate_seeds.py \
        --runs experiments/ppo_k10_s1 experiments/ppo_k10_s2 experiments/ppo_k10_s3 \
        --output-dir experiments/ppo_k10_seeds
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

BUCKETS = ('small (6-12)', 'medium (16-22)', 'large (28-30)')

# Config keys that must agree for runs to count as replicates of one configuration.
_REPLICATE_KEYS = ('map_names', 'k_values', 'num_iterations', 'max_turns', 'mcts_budget',
                   'num_eval_episodes', 'eval_interval', 'batch_size', 'num_epochs')


def size_bucket(n_territories: int) -> str:
    if n_territories <= 12:
        return BUCKETS[0]
    if n_territories <= 22:
        return BUCKETS[1]
    return BUCKETS[2]


# --------------------------------------------------------------------------- loading

@dataclass
class Run:
    label: str
    path: Path
    seed: Optional[int]
    n_eval: Optional[int]
    args: Dict
    by_k: Dict[int, Dict]  # K -> {'iters': [int], 'curves': {map: [float]}}


def load_run(path) -> Run:
    """Read one k_sweep_ppo results.json (or the directory holding it)."""
    path = Path(path)
    if path.is_dir():
        path = path / 'results.json'
    data = json.loads(path.read_text(encoding='utf-8'))
    args = data.get('args') or {}
    by_k = {}
    for entry in data['results']:
        by_k[int(entry['K'])] = {
            'iters': [int(i) for i in entry['eval_iterations']],
            'curves': {m: [float(v) for v in c] for m, c in entry['per_map_win_rates'].items()},
        }
    seed = args.get('seed')
    n_eval = args.get('num_eval_episodes')
    label = path.parent.name if path.name == 'results.json' else path.stem
    if seed is not None:
        label = f'{label} (seed {seed})'
    return Run(label=label, path=path, seed=None if seed is None else int(seed),
               n_eval=None if n_eval is None else int(n_eval), args=args, by_k=by_k)


def replicate_warnings(runs: Sequence[Run]) -> List[str]:
    """Things that make the runs something other than replicates of one configuration."""
    out = []
    for key in _REPLICATE_KEYS:
        vals = {json.dumps(r.args.get(key), sort_keys=True, default=str) for r in runs}
        if len(vals) > 1:
            out.append(f"runs disagree on '{key}': {sorted(vals)}")
    seeds = [r.seed for r in runs]
    known = [s for s in seeds if s is not None]
    if len(known) != len(set(known)):
        out.append(f'duplicate seeds: {seeds}')
    if any(s is None for s in seeds):
        out.append('some runs record no seed (entropy-seeded, pre-502834c); treated as distinct replicates')
    return out


# --------------------------------------------------------------------------- alignment

@dataclass
class Aligned:
    K: int
    iters: np.ndarray        # [P]
    maps: List[str]          # sorted by (n_territories, name)
    sizes: Dict[str, int]
    labels: List[str]        # one per seed
    values: np.ndarray       # [S, M, P]
    warnings: List[str]


def align(runs: Sequence[Run], K: int, sizes: Optional[Dict[str, int]] = None) -> Aligned:
    """Stack the runs' K curves on the eval points and maps they share."""
    picked = [(r.label, r.by_k[K]) for r in runs if K in r.by_k]
    if not picked:
        raise ValueError(f'no run has K={K}')
    warns = []
    common_iters = sorted(set.intersection(*[set(k['iters']) for _, k in picked]))
    if not common_iters:
        raise ValueError(f'K={K}: the runs share no eval iteration')
    if any(set(k['iters']) != set(common_iters) for _, k in picked):
        warns.append(f'K={K}: eval iterations differ across runs; using the {len(common_iters)} they share')
    common_maps = set.intersection(*[set(k['curves']) for _, k in picked])
    if any(set(k['curves']) != common_maps for _, k in picked):
        warns.append(f'K={K}: map rosters differ across runs; using the {len(common_maps)} they share')
    if sizes is None:
        from parallel_risk.env.map_config import MapRegistry
        sizes = {m: MapRegistry.get(m).n_territories for m in common_maps}
    maps = sorted(common_maps, key=lambda m: (sizes[m], m))
    values = np.full((len(picked), len(maps), len(common_iters)), np.nan)
    for s, (_, k) in enumerate(picked):
        pos = {it: j for j, it in enumerate(k['iters'])}
        for mi, m in enumerate(maps):
            curve = k['curves'][m]
            for p, it in enumerate(common_iters):
                j = pos[it]
                if j < len(curve):
                    values[s, mi, p] = curve[j]
    if np.isnan(values).any():
        warns.append(f'K={K}: some curves are shorter than their eval_iterations (interrupted run?); '
                     f'missing points are NaN')
    return Aligned(K=K, iters=np.array(common_iters), maps=maps, sizes=sizes,
                   labels=[lbl for lbl, _ in picked], values=values, warnings=warns)


# --------------------------------------------------------------------------- statistics

def t_interval(values: np.ndarray, axis: int = 0, ci: float = 0.95):
    """Mean, sample sd and half-width of the t-interval along `axis`; sd and half are NaN when n < 2."""
    from scipy import stats
    n = values.shape[axis]
    mean = values.mean(axis=axis)
    if n < 2:
        nan = np.full_like(mean, np.nan, dtype=float)
        return mean, nan, nan.copy()
    sd = values.std(axis=axis, ddof=1)
    half = stats.t.ppf(0.5 + ci / 2, n - 1) * sd / math.sqrt(n)
    return mean, sd, half


def curve_groups(al: Aligned, ci: float = 0.95) -> Dict[str, Dict]:
    """Per-seed aggregate curves and their across-seed stats for 'all' and each populated bucket."""
    groups = {'all': list(range(len(al.maps)))}
    for b in BUCKETS:
        idx = [i for i, m in enumerate(al.maps) if size_bucket(al.sizes[m]) == b]
        if idx:
            groups[b] = idx
    out = {}
    for name, idx in groups.items():
        per_seed = al.values[:, idx, :].mean(axis=1)  # [S, P]
        mean, sd, half = t_interval(per_seed, ci=ci)
        out[name] = {
            'n_maps': len(idx), 'per_seed': per_seed, 'mean': mean, 'sd': sd, 'ci_half': half,
            'min': per_seed.min(axis=0), 'max': per_seed.max(axis=0),
        }
    return out


def seed_peaks(iters: np.ndarray, per_seed: np.ndarray) -> List[Dict]:
    """Iteration and value of each seed's best aggregate eval point."""
    out = []
    for s in range(per_seed.shape[0]):
        p = int(np.nanargmax(per_seed[s]))
        out.append({'peak_iteration': int(iters[p]), 'peak_value': float(per_seed[s, p]),
                    'final_value': float(per_seed[s, -1])})
    return out


def tail_slope(iters: np.ndarray, per_seed: np.ndarray, tail_fraction: float = 0.25,
               ci: float = 0.95) -> Dict:
    """OLS slope (per 100 iterations) of each seed's aggregate over the tail, and a verdict across seeds."""
    P = len(iters)
    n_tail = min(P, max(3, int(math.ceil(P * tail_fraction))))
    if n_tail < 2:
        return {'verdict': 'too few eval points', 'n_tail_points': n_tail}
    x = iters[-n_tail:].astype(float)
    slopes = np.array([np.polyfit(x, per_seed[s, -n_tail:], 1)[0] * 100.0
                       for s in range(per_seed.shape[0])])
    mean, _, half = t_interval(slopes, ci=ci)
    S = len(slopes)
    eps = 1e-9  # polyfit on a flat curve returns a slope of ~1e-17, not 0
    if S < 2:
        verdict = 'single seed (no interval)'
    elif mean - half > eps:
        verdict = 'rising'
    elif mean + half < -eps:
        verdict = 'falling'
    else:
        verdict = 'flat or inconclusive'
    return {
        'n_tail_points': int(n_tail), 'from_iteration': int(x[0]), 'to_iteration': int(x[-1]),
        'per_seed_slope_per_100_iters': slopes.tolist(),
        'mean_slope_per_100_iters': float(mean),
        'ci_half': None if np.isnan(half) else float(half),
        'verdict': verdict,
    }


def per_map_final(al: Aligned, n_eval: Optional[int], ci: float = 0.95) -> List[Dict]:
    """Final-point rows per map: across-seed stats next to the binomial SE of one evaluation."""
    final = al.values[:, :, -1]  # [S, M]
    mean, sd, half = t_interval(final, ci=ci)
    rows = []
    for mi, m in enumerate(al.maps):
        p = float(mean[mi])
        binom = math.sqrt(max(p * (1 - p), 0.0) / n_eval) if n_eval else float('nan')
        row = {
            'map': m, 'n_territories': al.sizes[m], 'bucket': size_bucket(al.sizes[m]),
            'n_seeds': int(final.shape[0]), 'final_mean': p,
            'final_sd': float(sd[mi]), 'ci_half': float(half[mi]),
            'final_min': float(final[:, mi].min()), 'final_max': float(final[:, mi].max()),
            'binomial_se': binom,
            'seed_sd_over_binomial_se': (float(sd[mi]) / binom) if (binom > 0 and not np.isnan(sd[mi])) else float('nan'),
            'per_seed': final[:, mi].tolist(),
        }
        rows.append(row)
    return rows


@dataclass
class KSummary:
    K: int
    aligned: Aligned
    groups: Dict[str, Dict]
    peaks: List[Dict]
    tail: Dict
    per_map: List[Dict]
    n_eval: Optional[int]


def summarize_k(runs: Sequence[Run], K: int, n_eval: Optional[int] = None,
                tail_fraction: float = 0.25, ci: float = 0.95,
                sizes: Optional[Dict[str, int]] = None) -> KSummary:
    al = align(runs, K, sizes=sizes)
    if n_eval is None:
        n_evals = {r.n_eval for r in runs if K in r.by_k and r.n_eval is not None}
        n_eval = n_evals.pop() if len(n_evals) == 1 else None
    groups = curve_groups(al, ci=ci)
    return KSummary(
        K=K, aligned=al, groups=groups, n_eval=n_eval,
        peaks=seed_peaks(al.iters, groups['all']['per_seed']),
        tail=tail_slope(al.iters, groups['all']['per_seed'], tail_fraction, ci),
        per_map=per_map_final(al, n_eval, ci=ci),
    )


def summary_to_json(ks: KSummary) -> Dict:
    al = ks.aligned
    return {
        'K': ks.K,
        'n_seeds': len(al.labels),
        'seeds': al.labels,
        'n_eval_per_map': ks.n_eval,
        'eval_iterations': al.iters.tolist(),
        'maps': al.maps,
        'warnings': al.warnings,
        'groups': {
            name: {
                'n_maps': g['n_maps'],
                'mean': g['mean'].tolist(), 'sd': _nan_list(g['sd']), 'ci_half': _nan_list(g['ci_half']),
                'min': g['min'].tolist(), 'max': g['max'].tolist(),
                'per_seed': g['per_seed'].tolist(),
                'final_mean': float(g['mean'][-1]),
                'final_ci_half': _nan_float(g['ci_half'][-1]),
            }
            for name, g in ks.groups.items()
        },
        'peaks_per_seed': ks.peaks,
        'tail': ks.tail,
        'per_map_final': ks.per_map,
    }


def _nan_list(a):
    return [None if np.isnan(v) else float(v) for v in a]


def _nan_float(v):
    return None if v is None or np.isnan(v) else float(v)


# --------------------------------------------------------------------------- outputs

def metric_label(runs: Sequence[Run]) -> str:
    budgets = {r.args.get('mcts_budget') for r in runs}
    b = budgets.pop() if len(budgets) == 1 and None not in budgets else '?'
    return f'win rate vs MCTS-uniform({b}) (draws count as losses)'


def write_csvs(summaries: Sequence[KSummary], out_dir: Path):
    with open(out_dir / 'aggregate_curves.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        max_seeds = max(len(s.aligned.labels) for s in summaries)
        w.writerow(['K', 'group', 'n_maps', 'iteration', 'mean', 'sd', 'ci95_half', 'min', 'max']
                   + [f'seed_{i + 1}' for i in range(max_seeds)])
        for ks in summaries:
            for name, g in ks.groups.items():
                for p, it in enumerate(ks.aligned.iters):
                    row = [ks.K, name, g['n_maps'], int(it), f"{g['mean'][p]:.4f}",
                           _fmt(g['sd'][p]), _fmt(g['ci_half'][p]),
                           f"{g['min'][p]:.4f}", f"{g['max'][p]:.4f}"]
                    row += [f"{g['per_seed'][s, p]:.4f}" for s in range(g['per_seed'].shape[0])]
                    w.writerow(row)
    with open(out_dir / 'per_map_final.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['K', 'map', 'n_territories', 'bucket', 'n_seeds', 'final_mean', 'final_sd',
                    'ci95_half', 'final_min', 'final_max', 'binomial_se', 'seed_sd_over_binomial_se',
                    'per_seed'])
        for ks in summaries:
            for r in ks.per_map:
                w.writerow([ks.K, r['map'], r['n_territories'], r['bucket'], r['n_seeds'],
                            f"{r['final_mean']:.4f}", _fmt(r['final_sd']), _fmt(r['ci_half']),
                            f"{r['final_min']:.4f}", f"{r['final_max']:.4f}", _fmt(r['binomial_se']),
                            _fmt(r['seed_sd_over_binomial_se']),
                            ' '.join(f'{v:.4f}' for v in r['per_seed'])])


def _fmt(v) -> str:
    return '' if v is None or (isinstance(v, float) and np.isnan(v)) else f'{v:.4f}'


# Chart chrome and the categorical slots (reference palette; light surface).
_SURFACE = '#fcfcfb'
_INK = '#0b0b0b'
_INK2 = '#52514e'
_MUTED = '#898781'
_GRID = '#e1e0d9'
_BASELINE = '#c3c2b7'
_SLOTS = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#4a3aa7', '#e34948']
_K_SLOT = {5: 0, 10: 1, 15: 2, 20: 3}  # colour follows the K value, never its position in the plot


def k_color(K: int, all_ks: Sequence[int]) -> str:
    if K in _K_SLOT:
        return _SLOTS[_K_SLOT[K]]
    extra = [k for k in sorted(all_ks) if k not in _K_SLOT]
    return _SLOTS[min(4 + extra.index(K), len(_SLOTS) - 1)]


def _band(g: Dict, n_seeds: int):
    """Lower/upper band to draw: the 95% t-interval (clipped to [0, 1]) from three seeds up,
    the seed range at two seeds, nothing for one. With n=2 the t-interval (t=12.7) would
    flood the plot; it stays in the tables."""
    if n_seeds >= 3:
        return np.clip(g['mean'] - g['ci_half'], 0, 1), np.clip(g['mean'] + g['ci_half'], 0, 1)
    if n_seeds == 2:
        return g['min'], g['max']
    return None, None


def _band_label(n_seeds: int) -> str:
    if n_seeds >= 3:
        return f'95% t-interval across seeds (n={n_seeds})'
    return 'range of the 2 seeds'


def _chrome(ax):
    ax.set_facecolor(_SURFACE)
    ax.yaxis.grid(True, color=_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)
    for spine in ('left', 'bottom'):
        ax.spines[spine].set_color(_BASELINE)
    ax.tick_params(colors=_MUTED, labelsize=9)


def plot_seed_curves(summaries: Sequence[KSummary], path: Path, metric: str):
    """Rows: K. Columns: all maps + each bucket. Seed lines, mean line, 95% band, parity hairline."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    all_ks = [s.K for s in summaries]
    cols = ['all'] + [b for b in BUCKETS if any(b in s.groups for s in summaries)]
    fig, axes = plt.subplots(len(summaries), len(cols), figsize=(4.2 * len(cols), 3.4 * len(summaries)),
                             squeeze=False, facecolor=_SURFACE)
    for r, ks in enumerate(summaries):
        c = k_color(ks.K, all_ks)
        S = len(ks.aligned.labels)
        for col, name in enumerate(cols):
            ax = axes[r][col]
            _chrome(ax)
            g = ks.groups.get(name)
            if g is None:
                ax.set_axis_off()
                continue
            it = ks.aligned.iters
            for s in range(S):
                ax.plot(it, g['per_seed'][s], color=c, lw=1, alpha=0.35, solid_capstyle='round')
            lo, hi = _band(g, S)
            if lo is not None:
                ax.fill_between(it, lo, hi, color=c, alpha=0.12, lw=0)
            ax.plot(it, g['mean'], color=c, lw=2, marker='o', ms=5, mfc=c, mec=_SURFACE, mew=1.2,
                    solid_joinstyle='round', solid_capstyle='round')
            ax.axhline(0.5, color=_BASELINE, lw=1)
            if col == 0:
                ax.text(it[0], 0.51, 'parity', color=_MUTED, fontsize=8, va='bottom', ha='left')
            ax.set_ylim(0, 1.02)
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
            ax.set_yticklabels(['0', '25', '50', '75', '100%'])
            ax.set_title(f"K={ks.K} · {name} ({g['n_maps']} maps)", color=_INK2, fontsize=10, loc='left')
            if r == len(summaries) - 1:
                ax.set_xlabel('training iteration', color=_MUTED, fontsize=9)
    n_seeds = max(len(s.aligned.labels) for s in summaries)
    handles = [
        Line2D([], [], color=_INK2, lw=2, marker='o', ms=5, mfc=_INK2, mec=_SURFACE, label='mean over maps, then over seeds'),
        Line2D([], [], color=_INK2, lw=1, alpha=0.4, label='one seed'),
    ]
    if n_seeds >= 2:
        handles.insert(1, Patch(facecolor=_INK2, alpha=0.15, label=_band_label(n_seeds)))
    fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False, fontsize=9,
               labelcolor=_INK2, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(f'{n_seeds} replicate runs · {metric}', color=_INK, fontsize=12, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(path, dpi=150, facecolor=_SURFACE)
    plt.close(fig)


def plot_per_map_final(summaries: Sequence[KSummary], path: Path, metric: str):
    """One row per map (sorted by size): final mean with its 95% interval, per-seed values as ticks."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    all_ks = [s.K for s in summaries]
    maps = summaries[0].aligned.maps
    for s in summaries[1:]:
        maps = [m for m in maps if m in s.aligned.maps]
    sizes = summaries[0].aligned.sizes
    n_k = len(summaries)
    n_seeds = max(len(s.aligned.labels) for s in summaries)
    fig, ax = plt.subplots(figsize=(8, 0.34 * len(maps) + 2.2), facecolor=_SURFACE)
    _chrome(ax)
    ax.xaxis.grid(True, color=_GRID, linewidth=0.8)
    ax.yaxis.grid(False)
    ys = np.arange(len(maps))[::-1]
    for ki, ks in enumerate(summaries):
        c = k_color(ks.K, all_ks)
        off = (ki - (n_k - 1) / 2) * 0.28
        rows = {r['map']: r for r in ks.per_map}
        for y, m in zip(ys, maps):
            r = rows[m]
            for v in r['per_seed']:
                ax.plot([v], [y + off], marker='|', ms=9, mew=1.2, color=c, alpha=0.5, ls='none')
            mean = r['final_mean']
            if r['n_seeds'] >= 3:
                lo, hi = max(0.0, mean - r['ci_half']), min(1.0, mean + r['ci_half'])
            elif r['n_seeds'] == 2:
                lo, hi = r['final_min'], r['final_max']
            else:
                lo = hi = mean
            ax.errorbar([mean], [y + off], xerr=[[mean - lo], [hi - mean]], fmt='o', ms=6,
                        color=c, mfc=c, mec=_SURFACE, mew=1.2, elinewidth=1.5, capsize=0)
    # bucket separators
    prev = None
    for y, m in zip(ys, maps):
        b = size_bucket(sizes[m])
        if prev is not None and b != prev:
            ax.axhline(y + 0.5, color=_GRID, lw=1)
        prev = b
    ax.set_yticks(ys)
    ax.set_yticklabels([f'{m} ({sizes[m]})' for m in maps], fontsize=9, color=_INK2)
    ax.set_xlim(-0.02, 1.02)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(['0', '25', '50', '75', '100%'])
    ax.axvline(0.5, color=_BASELINE, lw=1)
    ax.set_xlabel(f'final {metric}', color=_MUTED, fontsize=9)
    bar = ('mean and 95% t-interval' if n_seeds >= 3 else
           'mean and range of the 2 seeds' if n_seeds == 2 else 'single seed')
    handles = [Line2D([], [], color=k_color(s.K, all_ks), marker='o', ms=6, lw=1.5,
                      mec=_SURFACE, label=f'K={s.K}: {bar}') for s in summaries]
    handles.append(Line2D([], [], color=_INK2, marker='|', ms=9, ls='none', alpha=0.6, label='one seed'))
    ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(0, -0.06), frameon=False,
              fontsize=9, labelcolor=_INK2, ncol=2)
    ax.set_title(f'Final eval point, {n_seeds} seeds per K', color=_INK, fontsize=12, loc='left')
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=_SURFACE)
    plt.close(fig)


def print_report(runs: Sequence[Run], summaries: Sequence[KSummary], warnings: Sequence[str], metric: str):
    print(f'{len(runs)} runs; metric: {metric}')
    for r in runs:
        print(f'  {r.label}: {r.path}')
    for w in warnings:
        print(f'  WARNING: {w}')
    for ks in summaries:
        al = ks.aligned
        for w in al.warnings:
            print(f'  WARNING: {w}')
        S = len(al.labels)
        print(f'\nK={ks.K}  ({S} seeds, {len(al.maps)} maps, eval points {int(al.iters[0])}..{int(al.iters[-1])}, '
              f'n_eval={ks.n_eval})')
        for name, g in ks.groups.items():
            half = g['ci_half'][-1]
            band = f' +/- {half:.3f}' if not np.isnan(half) else ''
            print(f'  final {name:16s} {g["mean"][-1]:.3f}{band}   '
                  f'[seeds {g["min"][-1]:.3f}..{g["max"][-1]:.3f}]   ({g["n_maps"]} maps)')
        print('  peaks per seed: ' + ', '.join(
            f"iter {p['peak_iteration']} @ {p['peak_value']:.3f} (final {p['final_value']:.3f})" for p in ks.peaks))
        t = ks.tail
        if 'mean_slope_per_100_iters' in t:
            half = f" +/- {t['ci_half']:.4f}" if t['ci_half'] is not None else ''
            print(f"  tail {t['from_iteration']}..{t['to_iteration']} ({t['n_tail_points']} pts): "
                  f"slope {t['mean_slope_per_100_iters']:+.4f}{half} per 100 iters -> {t['verdict']}")
        noisy = [r for r in ks.per_map if not np.isnan(r['seed_sd_over_binomial_se']) and r['seed_sd_over_binomial_se'] > 2]
        if noisy:
            print(f'  maps where seeds disagree by > 2x the eval noise ({len(noisy)}):')
            for r in noisy:
                print(f"    {r['map']:16s} mean {r['final_mean']:.3f}  seed sd {r['final_sd']:.3f}  "
                      f"binomial se {r['binomial_se']:.3f}  per seed {' '.join(f'{v:.2f}' for v in r['per_seed'])}")


def main(argv=None):
    p = argparse.ArgumentParser(description='Aggregate replicate PPO runs into mean +/- CI')
    p.add_argument('--runs', nargs='+', required=True, help='run directories (with results.json) or results.json paths')
    p.add_argument('--output-dir', required=True)
    p.add_argument('--n-eval', type=int, default=None, help='eval games per map per point (default: from the runs)')
    p.add_argument('--tail-fraction', type=float, default=0.25, help='fraction of eval points in the slope test')
    p.add_argument('--ci', type=float, default=0.95)
    p.add_argument('--no-plots', action='store_true')
    args = p.parse_args(argv)

    from parallel_risk.provenance import code_provenance, warn_if_dirty
    code = code_provenance()
    warn_if_dirty(code)
    runs = [load_run(r) for r in args.runs]
    warns = replicate_warnings(runs)
    ks_all = sorted({k for r in runs for k in r.by_k})
    summaries = [summarize_k(runs, K, n_eval=args.n_eval, tail_fraction=args.tail_fraction, ci=args.ci)
                 for K in ks_all]
    metric = metric_label(runs)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        'code': code,
        'runs': [{'label': r.label, 'path': str(r.path), 'seed': r.seed, 'n_eval': r.n_eval} for r in runs],
        'metric': metric,
        'ci': args.ci,
        'tail_fraction': args.tail_fraction,
        'warnings': warns,
        'per_k': [summary_to_json(s) for s in summaries],
    }
    (out_dir / 'summary.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')
    write_csvs(summaries, out_dir)
    if not args.no_plots:
        plot_seed_curves(summaries, out_dir / 'seed_curves.png', metric)
        plot_per_map_final(summaries, out_dir / 'per_map_final.png', metric)

    print_report(runs, summaries, warns, metric)
    print(f'\nwrote {out_dir / "summary.json"}, aggregate_curves.csv, per_map_final.csv'
          + ('' if args.no_plots else ', seed_curves.png, per_map_final.png'))


if __name__ == '__main__':
    main()
