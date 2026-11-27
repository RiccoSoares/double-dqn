"""Tournament tables T3-T5, the rating part of H3, the draw rule of §10.3 and figure P8 (SPEC.md §9.5, §10).

    python -m assignment.analysis.tournament --t1 assignment/runs/tournament/t1 --t2 assignment/runs/tournament/t2 \
        [--t2-eps05 assignment/runs/tournament/t2_eps05] --out assignment/results

Reads each round robin's results.json: 'ratings' (Bradley-Terry per group, 'all' and each size
bucket, with the bucket's maps) and 'outcomes', the games those ratings were fitted on. The
outcomes carry the per-seat order counters that assignment/tournament.py adds. (outcomes.jsonl
is not read: after a resume with fewer games or agents it can keep rows no rating uses.)
Writes tables/tournament.md, tables/tournament.json and figures/P8_tournament_ratings.{png,pdf}.
With --paper it writes only <out>/P8_tournament_ratings.pdf, the report's print-size version (see plots.py).

T1 plays only the training maps (3-6 territories), which round_robin's size buckets all put in
'small (6-12)'; that group repeats 'all', so T1 reports 'all' alone.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

from assignment.analysis.stats import t_ci, wilson

ALGOS = ('dqn', 'ddqn', 'ppo_eq', 'ppo', 'heuristic', 'seq_random', 'masked_random')
LEARNED = ('dqn', 'ddqn', 'ppo_eq', 'ppo')
LABELS = {'dqn': 'DQN', 'ddqn': 'Double DQN', 'ppo_eq': 'PPO (eq. budget)', 'ppo': 'PPO (final)',
          'heuristic': 'heuristic', 'seq_random': 'seq_random', 'masked_random': 'masked_random'}
TITLES = {'t1': 'Tournament T1 (the 8 training maps)', 't2': 'Tournament T2 (the 18 larger maps)',
          't2_eps05': 'Tournament T2, epsilon 0.05 pass of §10.3 (learned agents, buckets with > 50% draws)'}
DRAW_RULE = 0.5          # §10.3: in a T2 bucket, learned-vs-learned draws above this trigger the epsilon pass


def algo_of(name):
    m = re.fullmatch(r'(dqn|ddqn|ppo_eq|ppo)_s(\d+)', name)
    return (m.group(1), int(m.group(2))) if m else (name, None)


def load(run_dir, only_all=False):
    """(ratings {group: {agent: {elo, lo, hi, games}}}, group maps {group: set}, outcomes, anchor)."""
    res = json.loads((Path(run_dir) / 'results.json').read_text(encoding='utf-8'))
    every = set(res['maps'])
    ratings, group_maps = {}, {}
    for g, r in res['ratings'].items():
        if only_all and g != 'all':
            continue
        ratings[g] = {n: {'elo': e, 'lo': lo, 'hi': hi, 'games': int(k)}
                      for n, e, lo, hi, k in zip(r['names'], r['elo'], r['ci_lo'], r['ci_hi'], r['games'])}
        group_maps[g] = set(r['maps']) if r.get('maps') else every
    outcomes = res['outcomes']
    rated = set(ratings['all'])
    played = {o['a'] for o in outcomes} | {o['b'] for o in outcomes}
    if played != rated:
        raise ValueError(f'{run_dir}: outcomes name {sorted(played ^ rated)} that the ratings do not, or vice versa')
    return ratings, group_maps, outcomes, res['args'].get('anchor')


def _nan(x):
    return float('nan') if x is None else float(x)


# --------------------------------------------------------------------------- T3 and H3 (ratings)

def t3(ratings):
    out = {}
    for group, table in ratings.items():
        per = {}
        for name, r in table.items():
            algo, seed = algo_of(name)
            per.setdefault(algo, {})[seed] = r
        rows = {}
        for algo in ALGOS:
            if algo not in per:
                continue
            if algo in LEARNED:
                elos = {s: _nan(r['elo']) for s, r in sorted(per[algo].items())}
                rows[algo] = {'seeds': elos, 'mean_ci': list(t_ci(list(elos.values())))}
            else:
                r = per[algo][None]
                rows[algo] = {'elo': _nan(r['elo']), 'bootstrap_ci': [_nan(r['lo']), _nan(r['hi'])],
                              'games': r['games']}
        h3 = None
        if 'dqn' in per and 'ddqn' in per:
            seeds = sorted(set(per['dqn']) & set(per['ddqn']))
            d = [_nan(per['ddqn'][s]['elo']) - _nan(per['dqn'][s]['elo']) for s in seeds]
            h3 = {'seeds': seeds, 'd': d, 'mean_ci': list(t_ci(d))}
        out[group] = {'rows': rows, 'H3_rating_ddqn_minus_dqn': h3}
    return out


# --------------------------------------------------------------------------- T4 (algorithm vs algorithm)

def t4(outcomes, group_maps, draw_rule=False):
    out = {}
    for g, maps in group_maps.items():
        cells = {}
        ll = {'games': 0, 'draws': 0, 'turns': 0}
        for o in outcomes:
            if o['map'] not in maps:
                continue
            aa, ab = algo_of(o['a'])[0], algo_of(o['b'])[0]
            if aa in LEARNED and ab in LEARNED:
                ll['games'] += 1
                ll['draws'] += o['result'] == 0
                ll['turns'] += o['turns']
            if aa == ab:
                continue
            for x, y, res in ((aa, ab, o['result']), (ab, aa, -o['result'])):
                c = cells.setdefault(x, {}).setdefault(y, {'games': 0, 'wins': 0, 'draws': 0, 'turns': 0})
                c['games'] += 1
                c['wins'] += res == 1
                c['draws'] += res == 0
                c['turns'] += o['turns']
        for x in cells:
            for c in cells[x].values():
                k = c['wins'] + 0.5 * c['draws']
                c['score'] = k / c['games']
                c['wilson'] = list(wilson(k, c['games']))
                c['draw_rate'] = c['draws'] / c['games']
                c['mean_turns'] = c['turns'] / c['games']
        ll_rate = ll['draws'] / ll['games'] if ll['games'] else float('nan')
        out[g] = {'cells': cells, 'learned_vs_learned': {
            'games': ll['games'], 'draw_rate': ll_rate,
            'mean_turns': ll['turns'] / ll['games'] if ll['games'] else float('nan'),
            'draw_rule_triggered': bool(draw_rule and g != 'all' and ll_rate > DRAW_RULE)}}
    return out


# --------------------------------------------------------------------------- T5 (orders per agent)

STAT_KEYS = ('turns', 'orders', 'moves', 'move_troops', 'rejected')


def t5(outcomes, group_maps):
    out = {}
    for g, maps in group_maps.items():
        sums = {}
        for o in outcomes:
            if o['map'] not in maps:
                continue
            for side in ('a', 'b'):
                st = o.get(f'{side}_stats') or {}
                s = sums.setdefault(o[side], dict.fromkeys(STAT_KEYS, 0))
                for k in STAT_KEYS:
                    s[k] += st.get(k, 0)
        agents = {}
        for name, s in sums.items():
            agents[name] = dict(s, orders_per_turn=s['orders'] / max(1, s['turns']),
                                rejected_rate=s['rejected'] / max(1, s['orders']),
                                troops_per_move=s['move_troops'] / max(1, s['moves']))
        algos = {}
        for algo in ALGOS:
            names = [n for n in agents if algo_of(n)[0] == algo]
            if names:
                algos[algo] = {k: float(np.mean([agents[n][k] for n in names]))
                               for k in ('orders_per_turn', 'rejected_rate', 'troops_per_move')}
                algos[algo]['agents'] = len(names)
        out[g] = {'agents': agents, 'algorithms': algos}
    return out


# --------------------------------------------------------------------------- Markdown

def _f(x, fmt='{:+.0f}'):
    return '' if x is None or (isinstance(x, float) and np.isnan(x)) else fmt.format(x)


def _anchor_note(res):
    a = res['anchor']
    if a and a in res['ratings_raw'].get('all', {}):
        return f'{a} = 0'
    return 'mean rating = 0'


def markdown(name, res):
    lines = [f'# {TITLES.get(name, name)}', '', f"{res['games']} games.", '']
    lines += [f"## T3: Bradley-Terry ratings (Elo units, {_anchor_note(res)})", '',
              '| group | algorithm | rating [95% CI] | per seed |', '|---|---|---|---|']
    for g, r in res['t3'].items():
        for algo, row in r['rows'].items():
            if 'mean_ci' in row:
                m, lo, hi = row['mean_ci']
                seeds = ', '.join(f"s{s} {_f(e)}" for s, e in row['seeds'].items())
                lines.append(f"| {g} | {LABELS[algo]} | {_f(m)} [{_f(lo)}, {_f(hi)}] (t, seeds) | {seeds} |")
            else:
                lo, hi = row['bootstrap_ci']
                lines.append(f"| {g} | {LABELS[algo]} | {_f(row['elo'])} [{_f(lo)}, {_f(hi)}] (bootstrap) | |")
    h3 = [(g, r['H3_rating_ddqn_minus_dqn']) for g, r in res['t3'].items() if r['H3_rating_ddqn_minus_dqn']]
    if h3:
        lines += ['', '| group | H3: rating Double DQN - DQN, paired by seed [95% t CI] | per seed |', '|---|---|---|']
        for g, h in h3:
            m, lo, hi = h['mean_ci']
            lines.append(f"| {g} | {_f(m)} [{_f(lo)}, {_f(hi)}] | "
                         + ', '.join(f's{s} {_f(x)}' for s, x in zip(h['seeds'], h['d'])) + ' |')
    for g, r in res['t4'].items():
        cells = r['cells']
        algos = [a for a in ALGOS if a in cells]
        lines += ['', f'## T4 ({g}): score of the row against the column (draw = 1/2) [95% Wilson CI]', '',
                  '| | ' + ' | '.join(LABELS[a] for a in algos) + ' |', '|---' * (len(algos) + 1) + '|']
        for x in algos:
            row = []
            for y in algos:
                c = cells[x].get(y)
                row.append('—' if c is None else f"{c['score']:.2f} [{c['wilson'][0]:.2f}, {c['wilson'][1]:.2f}]")
            lines.append(f'| {LABELS[x]} | ' + ' | '.join(row) + ' |')
        ll = r['learned_vs_learned']
        flag = ' **(above 50%: the epsilon 0.05 pass of §10.3 applies)**' if ll['draw_rule_triggered'] else ''
        lines.append(f"\nLearned vs learned agents: {ll['games']} games, draw rate {_f(ll['draw_rate'], '{:.2f}')}, "
                     f"mean length {_f(ll['mean_turns'], '{:.1f}')} turns{flag}.")
    lines += ['', '## T5: orders per agent (every turn but the last of each game)', '',
              '| group | algorithm | agents | orders per turn | rejected orders | troops per move order |',
              '|---|---|---|---|---|---|']
    for g, r in res['t5'].items():
        for algo, a in r['algorithms'].items():
            lines.append(f"| {g} | {LABELS[algo]} | {a['agents']} | {a['orders_per_turn']:.2f} | "
                         f"{a['rejected_rate']:.3f} | {a['troops_per_move']:.1f} |")
    return lines


# --------------------------------------------------------------------------- P8

PAPER_LABELS = dict(LABELS, ppo_eq='PPO-eq', ppo='PPO-final')      # the report's names
# Report panel titles. round_robin calls the first T2 bucket 'small (6-12)', but T2 has no map below 8
# territories, so the report names it by the sizes it holds; T1's maps have 3 to 6 territories.
# Two lines each: a panel is about 0.9 in wide at print size, narrower than the titles at 8 pt.
PAPER_TITLES = {('t1', 'all'): 'T1 · training\nmaps (3–6)', ('t2', 'all'): 'T2 · all maps\n ',
                ('t2', 'small (6-12)'): 'T2 · small\n(8–12)', ('t2', 'medium (16-22)'): 'T2 · medium\n(16–22)',
                ('t2', 'large (28-30)'): 'T2 · large\n(28–30)'}


def p8(results, out, paper=False):
    """Ratings per agent and group. Default: one column per agent. paper: the report's horizontal dot plot
    (agents down the shared y axis, rating along x), same marks, colours and intervals."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from assignment.analysis.plots import COLORS, MUTED, INK2, TEXT_WIDTH, _style, _save
    _style(paper)
    color = {'dqn': COLORS['dqn'], 'ddqn': COLORS['ddqn'], 'ppo_eq': COLORS['ppo'], 'ppo': COLORS['ppo'],
             'heuristic': INK2, 'seq_random': MUTED, 'masked_random': MUTED}
    panels = [(name, g, res['t3'][g]['rows']) for name, res in results.items() if name in ('t1', 't2')
              for g in res['t3']]
    if not panels:
        return
    if paper:
        fig, axes = plt.subplots(1, len(panels), figsize=(TEXT_WIDTH, 2.35), sharex=True, sharey=True,
                                 squeeze=False)
    else:
        fig, axes = plt.subplots(1, len(panels), figsize=(2.3 * len(panels) + 0.8, 3.6), sharey=True,
                                 squeeze=False)
    for ax, (name, g, rows) in zip(axes[0], panels):
        algos = [a for a in ALGOS if a in rows]
        for i, algo in enumerate(algos):
            row = rows[algo]
            hollow = algo == 'ppo_eq'
            if 'seeds' in row:
                ys = np.array(list(row['seeds'].values()))
                jitter = np.linspace(-0.12, 0.12, len(ys)) if len(ys) > 1 else np.zeros(1)
                if paper:
                    ax.scatter(ys, i + jitter, s=9, color=color[algo], alpha=0.55, linewidths=0, zorder=2)
                else:
                    ax.scatter(i + jitter, ys, s=16, color=color[algo], alpha=0.55, linewidths=0, zorder=2)
                m, lo, hi = row['mean_ci']
            else:
                m, (lo, hi) = row['elo'], row['bootstrap_ci']
            err = None if np.isnan(lo) or np.isnan(hi) else [[m - lo], [hi - m]]
            if paper:
                ax.errorbar([m], [i], xerr=err, fmt='o', ms=4.5, color=color[algo],
                            mfc='white' if hollow else color[algo], mec=color[algo], mew=1.1, elinewidth=1.1,
                            capsize=0, zorder=3)
            else:
                ax.errorbar([i], [m], yerr=err, fmt='o', ms=7, color=color[algo],
                            mfc='white' if hollow else color[algo], mec=color[algo], mew=1.6, elinewidth=1.4,
                            capsize=0, zorder=3)
        if paper:
            ax.axvline(0, color=MUTED, lw=0.8, ls=':')
            ax.set_title(PAPER_TITLES.get((name, g), f'{name.upper()} · {g}'), loc='left')
            ax.grid(axis='y', visible=False)
        else:
            ax.axhline(0, color=MUTED, lw=0.8, ls=':')
            ax.set_xticks(range(len(algos)))
            ax.set_xticklabels([LABELS[a] for a in algos], rotation=55, ha='right', fontsize=7.5)
            ax.set_title(f"{name.upper()} · {'training maps' if name == 't1' else g}", fontsize=8.5, loc='left')
            ax.grid(axis='x', visible=False)
    if paper:       # the caption explains dots, intervals and the hollow marker
        algos = [a for a in ALGOS if a in panels[0][2]]
        axes[0][0].set_yticks(range(len(algos)))
        axes[0][0].set_yticklabels([PAPER_LABELS[a] for a in algos])
        axes[0][0].invert_yaxis()       # shared: the first agent on top in every panel
        axes[0][0].tick_params(axis='y', length=0)
        fig.supxlabel('rating (Elo units, masked_random = 0)')
    else:
        axes[0][0].set_ylabel('rating (Elo units, masked_random = 0)')
        fig.suptitle('Tournament ratings: seeds (dots), mean with 95% t CI over seeds (learned agents)\n'
                     'or bootstrap CI (references); hollow = PPO at the Q arms\' experience',
                     fontsize=9, x=0.01, ha='left', color=INK2)
        fig.tight_layout()
    _save(fig, out, 'P8_tournament_ratings', paper)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--t1', default=None)
    p.add_argument('--t2', default=None)
    p.add_argument('--t2-eps05', default=None)
    p.add_argument('--out', required=True)
    p.add_argument('--paper', action='store_true',
                   help='only the report figure: <out>/P8_tournament_ratings.pdf at printed size, no tables '
                        '(out = assignment/report/media)')
    args = p.parse_args(argv)
    out = Path(args.out)
    results = {}
    for name, d in (('t1', args.t1), ('t2', args.t2), ('t2_eps05', args.t2_eps05)):
        if d and (Path(d) / 'results.json').exists():
            ratings, group_maps, outcomes, anchor = load(d, only_all=(name == 't1'))
            results[name] = {'games': len(outcomes), 'maps': {g: sorted(m) for g, m in group_maps.items()},
                             'anchor': anchor, 'ratings_raw': ratings, 't3': t3(ratings),
                             't4': t4(outcomes, group_maps, draw_rule=(name == 't2')),
                             't5': t5(outcomes, group_maps)}
    if args.paper:
        p8(results, out, paper=True)
        print('figure written to', out)
        return
    lines = []
    for name, res in results.items():
        lines += markdown(name, res) + ['']
    (out / 'tables').mkdir(parents=True, exist_ok=True)
    (out / 'tables' / 'tournament.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    (out / 'tables' / 'tournament.json').write_text(json.dumps(results, indent=1, default=float))
    p8(results, out / 'figures')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
