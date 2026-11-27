"""Figures P1-P7 of SPEC.md §9.5 (static PNG + PDF for the report).

    python -m assignment.analysis.plots --runs assignment/runs/main/* --ppo-eval assignment/results/ppo_eval.json \
        --out assignment/results/figures

Colours: the reference categorical palette, first three slots (validated all-pairs):
DDQN = slot 1 blue, DQN = slot 2 orange, PPO = slot 3 aqua. Estimates are solid lines, the
ground truth dashed (identity never rests on colour alone). Labels in English (LANG).

--paper draws the same data at the size the report prints them (assignment/report/main.tex,
text width 6.5 in, each figure included at 100%): text of 7-8 pt, no suptitles (the captions
carry them), the paper's names and math, and only the PDF, at exactly the figure size:

    python -m assignment.analysis.plots --runs assignment/runs/main/* --ppo-eval assignment/results/ppo_eval.json \
        --out assignment/report/media --paper
"""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter  # noqa: E402

from assignment.analysis.data import by_algo, load_evals, load_log, load_decisions, MAPS  # noqa: E402

LANG = 'en'
COLORS = {'ddqn': '#2a78d6', 'dqn': '#eb6834', 'ppo': '#1baf7a'}
NAMES = {'ddqn': 'Double DQN', 'dqn': 'DQN', 'ppo': 'PPO'}
INK, INK2, MUTED, GRID, AXIS = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7'
SURFACE = '#fcfcfb'

TEXT_WIDTH = 6.5        # report text width (in); a paper figure is drawn at its \includegraphics width
PAPER_RC = {            # sizes in points at print size (the paper's body text is 10 pt)
    'font.size': 7.5, 'axes.titlesize': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'legend.fontsize': 7.5, 'figure.labelsize': 8, 'lines.linewidth': 1.3, 'axes.linewidth': 0.6,
    'grid.linewidth': 0.4, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.minor.width': 0.4,
    'ytick.minor.width': 0.4, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'xtick.minor.size': 1.5,
    'ytick.minor.size': 1.5, 'xtick.major.pad': 2, 'ytick.major.pad': 2, 'axes.labelpad': 2.5,
    'axes.titlepad': 4, 'legend.handlelength': 1.8, 'legend.borderaxespad': 0.3, 'legend.columnspacing': 1.2,
    'figure.constrained_layout.use': True, 'figure.constrained_layout.h_pad': 0.04,
    'figure.constrained_layout.w_pad': 0.04, 'pdf.fonttype': 42,
    'xtick.labelcolor': INK2, 'ytick.labelcolor': INK2,     # 68% black: the MUTED grey prints too faint
}


def _style(paper=False):
    plt.rcParams.update({
        'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
        'axes.edgecolor': AXIS, 'axes.labelcolor': INK2, 'xtick.color': MUTED, 'ytick.color': MUTED,
        'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.spines.top': False,
        'axes.spines.right': False, 'font.size': 9, 'axes.titlesize': 9.5, 'axes.titlecolor': INK,
        'legend.frameon': False, 'lines.linewidth': 2.0, 'font.family': 'sans-serif',
    })
    if paper:
        plt.rcParams.update(PAPER_RC)


def _save(fig, out, name, paper=False):
    out.mkdir(parents=True, exist_ok=True)
    if paper:       # PDF only, page = figure size (no tight bbox), so the report includes it at 100%
        fig.savefig(out / f'{name}.pdf')
    else:
        for ext in ('png', 'pdf'):
            fig.savefig(out / f'{name}.{ext}', dpi=160, bbox_inches='tight')
    plt.close(fig)


def _plain_log_ticks(axis, ticks=None):
    """Plain numbers (0.01, 0.1, 1) instead of 10^k on a log axis, which would print the exponent below 7 pt."""
    if ticks is not None:
        axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    axis.set_minor_formatter(NullFormatter())


def _band(ax, xs, ys_per_seed, color, ls='-', label=None, **line_kw):
    """Median over seeds with a min-max band. ys_per_seed: list of arrays aligned to xs.
    line_kw: extra options for the median line (e.g. markers)."""
    Y = np.array(ys_per_seed, dtype=float)
    med = np.nanmedian(Y, 0)
    ax.fill_between(xs, np.nanmin(Y, 0), np.nanmax(Y, 0), color=color, alpha=0.14, linewidth=0)
    ax.plot(xs, med, color=color, ls=ls, label=label, **line_kw)
    return med


def _aligned(infos, key, opponent='seq_random', map_name='_mean'):
    """xs (transitions, in millions) and per-seed y arrays for the checkpoints all seeds share."""
    per = []
    for info in infos:
        ev = load_evals(info['dir'])          # periodic checkpoints and final.pt (the 2 M point)
        per.append({d['transitions'] // 1000 * 1000: d['opponents'][opponent][map_name][key] for d in ev
                    if opponent in d['opponents'] and map_name in d['opponents'][opponent]})
    common = sorted(set.intersection(*[set(p) for p in per])) if per else []
    xs = np.array(common) / 1e6
    return xs, [np.array([p[x] for x in common]) for p in per]


def p1_fig3(groups, out, paper=False):
    """P1: van Hasselt Fig. 3 analogue: V_hat (mean max Q at j=0, solid) and V (mean realised G, dashed)."""
    panels = ['_mean'] + MAPS
    fig, axes = plt.subplots(3, 3, figsize=(TEXT_WIDTH, 5.4) if paper else (10.5, 8.2), sharex=True)
    mean_title = 'all training maps' if paper else 'all training maps (equal weights)'
    for ax, m in zip(axes.flat, panels):
        for algo in ('dqn', 'ddqn'):
            if algo not in groups:
                continue
            xs, vh = _aligned(groups[algo], 'V_hat', map_name=m)
            _, v = _aligned(groups[algo], 'V', map_name=m)
            if not len(xs):
                continue
            _band(ax, xs, vh, COLORS[algo], '-', f'{NAMES[algo]} estimate' if m == '_mean' else None)
            med_v = _band(ax, xs, v, COLORS[algo], '--', f'{NAMES[algo]} true value' if m == '_mean' else None)
            ax.axhline(med_v[-1], color=COLORS[algo], ls=':', lw=1.0)
        ax.set_title(mean_title if m == '_mean' else m)
        ax.axhline(0, color=AXIS, lw=0.8)
    for ax in axes[-1]:
        ax.set_xlabel('training transitions (millions)')
    for ax in axes[:, 0]:
        ax.set_ylabel('value at turn start')
    handles, labels = axes.flat[0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=MUTED, ls=':', lw=1.0))
    if paper:       # the caption says what is plotted and over what
        labels.append('true value of the final policy')
        fig.legend(handles, labels, loc='outside lower center', ncol=3)
    else:
        labels.append('true value of the final policy (median over seeds)')
        fig.suptitle('Value estimates (solid) vs. true discounted return of the greedy policy (dashed); '
                     'median and min-max over seeds', color=INK, fontsize=10.5)
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        fig.legend(handles, labels, loc='lower center', ncol=5, fontsize=8, bbox_to_anchor=(0.5, 0.0))
    _save(fig, out, 'P1_value_estimates', paper)


def p2_delta(groups, out, paper=False):
    """P2: overestimation Delta at turn-start states over training. paper: beside it, on the same x axis, the
    greedy win rate against seq_random from the same checkpoint evaluations (median, min-max over seeds)."""
    if paper:
        fig, (ax, ax_win) = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.4), sharex=True)
    else:
        fig, ax = plt.subplots(figsize=(5.6, 3.4))
    for algo in ('dqn', 'ddqn'):
        if algo in groups:
            xs, d = _aligned(groups[algo], 'Delta')
            if len(xs):
                med = _band(ax, xs, d, COLORS[algo], '-', NAMES[algo])
                ax.annotate(NAMES[algo], (xs[-1], med[-1]), xytext=(4, 0), textcoords='offset points',
                            color=INK2, fontsize=7.5 if paper else 8, va='center')
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.set_xlabel('training transitions (millions)')
    if paper:       # the panel titles name the quantities; the lines are labelled at their ends
        ax.set_title('overestimation $\\Delta = \\hat V - V$')
        for algo in ('dqn', 'ddqn'):
            if algo in groups:
                xs, w = _aligned(groups[algo], 'win')
                if len(xs):
                    med = _band(ax_win, xs, w, COLORS[algo], '-', NAMES[algo])
                    ax_win.annotate(NAMES[algo], (xs[-1], med[-1]), xytext=(4, 0), textcoords='offset points',
                                    color=INK2, fontsize=7.5, va='center')
        ax_win.set_ylim(-0.02, 1.02)
        ax_win.set_xlabel('training transitions (millions)')
        ax_win.set_title('greedy win rate against seq_random')
    else:
        ax.set_ylabel('overestimation $\\Delta$ = $\\hat V - V$')
        ax.set_title('Overestimation at turn-start states (median, min-max over seeds)')
        ax.legend(loc='upper right', fontsize=8)
    _save(fig, out, 'P2_overestimation', paper)


def p3_sref(groups, out, paper=False):
    """P3: held-out states S_ref. Left: mean max Q (solid) and mean V_MC (dashed) at the Monte Carlo checkpoints.
    Right two: per-state max Q vs V_MC (256 rollouts, +-2 SE) at the final checkpoint, one panel per algorithm."""
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH, 2.45) if paper else (12.0, 3.8))
    q_name, v_name = (('$\\operatorname{max}_a Q$', '$\\hat V_{\\mathrm{MC}}$') if paper
                      else ('mean max Q', 'mean V_MC'))
    mark = {'marker': 'o', 'ms': 3} if paper else {}    # only 3 checkpoints: show them, not a smooth curve
    ax = axes[0]
    for algo in ('dqn', 'ddqn'):
        per_q, per_v = [], []
        for info in groups.get(algo, []):
            pts = {d['transitions'] // 1000 * 1000: (np.mean(d['sref_max_q']), np.mean(d['sref_v_mc']))
                   for d in load_evals(info['dir']) if 'sref_v_mc' in d}
            per_q.append(pts)
        common = sorted(set.intersection(*[set(p) for p in per_q])) if per_q else []
        if common:
            xs = np.array(common) / 1e6
            _band(ax, xs, [np.array([p[c][0] for c in common]) for p in per_q], COLORS[algo], '-',
                  f'{NAMES[algo]} {q_name}', **mark)
            _band(ax, xs, [np.array([p[c][1] for c in common]) for p in per_q], COLORS[algo], '--',
                  f'{NAMES[algo]} {v_name}', **mark)
    ax.set_xlabel('training transitions (millions)')
    if paper:       # legend below the figure: the panel is too narrow to hold it clear of the bands
        ax.set_ylabel('mean over held-out states')
        ax.set_title('over training')
    else:
        ax.set_ylabel('value on the held-out states')
        ax.set_title('Held-out states: estimate vs Monte Carlo')
        ax.legend(fontsize=7)
    for ax, algo in zip(axes[1:], ('dqn', 'ddqn')):
        for info in groups.get(algo, []):
            p = info['dir'] / 'eval' / 'final.json'
            if not p.exists():
                continue
            d = json.loads(p.read_text())
            if 'sref_v_mc256' not in d:
                continue
            q = np.array(d['sref_max_q'])[d['sref_sub_idx']]
            ax.errorbar(d['sref_v_mc256'], q, xerr=2 * np.array(d['sref_v_mc256_se']), fmt='o',
                        ms=2.2 if paper else 3, color=COLORS[algo], alpha=0.45,
                        elinewidth=0.5 if paper else 0.6, lw=0)
        lo, hi = -1.2, 1.4
        ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1, ls='--')
        ax.set_xlim(lo, hi)
        n_seeds = sum((info['dir'] / 'eval' / 'final.json').exists() for info in groups.get(algo, []))
        if paper:   # states, seeds, rollouts and the 2 SE bars are in the caption
            ax.set_title(f'{NAMES[algo]}, per state (final)')
            ax.set_xlabel('Monte Carlo value $\\hat V_{\\mathrm{MC}}(s)$')
            ax.set_ylabel('$\\operatorname{max}_a Q(s, a)$')
        else:
            ax.set_title(f'{NAMES[algo]}: 80 held-out states x {n_seeds} seeds, final checkpoint')
            ax.set_xlabel('Monte Carlo value (256 greedy rollouts, +-2 SE)')
            ax.set_ylabel('max$_a$ Q(s, a)')
    if paper:
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='outside lower center', ncol=4)
    else:
        fig.tight_layout()
    _save(fig, out, 'P3_heldout', paper)


def p6_legal_size(groups, out, paper=False):
    """P6: (max Q - G) at turn-start states against the size of L(s), within-map quartiles, final checkpoint."""
    fig, axes = plt.subplots(2, 4, figsize=(TEXT_WIDTH, 3.1) if paper else (11.5, 5.0), sharey=True)
    slopes = {}
    for algo in ('dqn', 'ddqn'):
        for mi, (ax, m) in enumerate(zip(axes.flat, MAPS)):
            per_seed = []
            for info in groups.get(algo, []):
                D = load_decisions(info['dir'])
                if D is None:
                    continue
                D = D[(D[:, 3] == 0) & np.isfinite(D[:, 11]) & (D[:, 0] == mi)]
                if len(D) < 8:
                    continue
                err, nl = D[:, 4] - D[:, 11], D[:, 7]
                qs = np.quantile(nl, [0.25, 0.5, 0.75])
                bins = np.digitize(nl, qs)
                per_seed.append([err[bins == b].mean() if (bins == b).any() else np.nan for b in range(4)])
            if per_seed:
                Y = np.array(per_seed)
                ax.plot(range(4), np.nanmedian(Y, 0), marker='o', ms=3 if paper else 4, color=COLORS[algo],
                        label=NAMES[algo])
            ax.set_title(m)
            ax.axhline(0, color=AXIS, lw=0.8)
            ax.set_xticks(range(4))
            ax.set_xticklabels(['Q1', 'Q2', 'Q3', 'Q4'])
        # slope of (max Q - G) on log |L(s)| with map fixed effects, per run
        for info in groups.get(algo, []):
            D = load_decisions(info['dir'])
            if D is None:
                continue
            D = D[(D[:, 3] == 0) & np.isfinite(D[:, 11])]
            X = np.column_stack([np.log(D[:, 7])] + [(D[:, 0] == k).astype(float) for k in range(len(MAPS))])
            coef = np.linalg.lstsq(X, D[:, 4] - D[:, 11], rcond=None)[0]
            slopes.setdefault(algo, []).append(float(coef[0]))
    axes.flat[0].legend(fontsize=7.5 if paper else 7)
    if paper:
        fig.supxlabel('quartile of $|\\mathcal{L}(s)|$ within the map')
        fig.supylabel('$\\operatorname{max}_a Q - G$ at turn start')
    else:
        fig.supxlabel('quartile of |L(s)| within the map', fontsize=9)
        fig.supylabel('max Q - G at turn start', fontsize=9)
        fig.tight_layout()
    _save(fig, out, 'P6_by_action_count', paper)
    if not paper:   # the slopes are an output of the analysis, not of the report figure
        (out / 'P6_slopes.json').write_text(json.dumps(slopes, indent=1))

def p4_batch_gap(groups, out, paper=False):
    fig, axes = plt.subplots(1, 2, figsize=(0.8 * TEXT_WIDTH, 2.1) if paper else (9.0, 3.3))
    lw = 0.7 if paper else 1.0
    for algo in ('dqn', 'ddqn'):
        for info in groups.get(algo, []):
            L = [r for r in load_log(info['dir']) if 'upd' in r]
            x = np.array([r['transitions'] for r in L]) / 1e6
            axes[0].plot(x, [max(1e-5, r['upd']['gap']) for r in L], color=COLORS[algo], lw=lw, alpha=0.6)
            axes[1].plot(x, [r['upd']['disagree'] for r in L], color=COLORS[algo], lw=lw, alpha=0.6)
    axes[0].set_yscale('log')
    if paper:
        axes[0].set_title('$y^{\\mathrm{DQN}} - y^{\\mathrm{DDQN}}$ on training batches')
        axes[1].set_title('online and target argmax differ')
        axes[0].set_ylabel('mean target gap')
        axes[1].set_ylabel('fraction of next states')
        _plain_log_ticks(axes[0].yaxis)
    else:
        axes[0].set_title('mean $y_{DQN} - y_{DDQN}$ on training batches')
        axes[1].set_title("online and target argmax differ at s'")
    for ax in axes:
        ax.set_xlabel('training transitions (millions)')
    handles = [plt.Line2D([], [], color=COLORS[a], label=f'{NAMES[a]} runs') for a in ('dqn', 'ddqn')]
    axes[1].legend(handles=handles, fontsize=7.5 if paper else 8)
    _save(fig, out, 'P4_target_diagnostics', paper)


def p5_microstep(groups, out, paper=False):
    fig, ax = plt.subplots(figsize=(0.55 * TEXT_WIDTH, 2.3) if paper else (5.2, 3.3))
    for algo in ('dqn', 'ddqn'):
        per_seed = []
        for info in groups.get(algo, []):
            D = load_decisions(info['dir'])
            if D is None:
                continue
            # turns that reach j = 4: key (map, game, turn)
            keys = {}
            for row in D:
                keys.setdefault((row[0], row[1], row[2]), []).append(row)
            full = [rows for rows in keys.values() if len(rows) >= 5]
            per_seed.append([np.mean([rows[j][4] - rows[j][11] for rows in full]) if full else np.nan
                             for j in range(5)])
        if per_seed:
            Y = np.array(per_seed)
            ax.plot(range(5), np.nanmedian(Y, 0), marker='o', ms=3.5 if paper else 5, color=COLORS[algo],
                    label=NAMES[algo])
            ax.fill_between(range(5), np.nanmin(Y, 0), np.nanmax(Y, 0), color=COLORS[algo], alpha=0.14, lw=0)
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.set_xticks(range(5))
    if paper:       # title in the caption; the legend takes its place above the axes, clear of the band
        ax.set_xlabel('micro-step $j$ (orders already chosen this turn)')
        ax.set_ylabel('$\\operatorname{max}_a Q - G$')
        ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2)
    else:
        ax.set_xlabel('micro-step j (orders already chosen this turn)')
        ax.set_ylabel('max Q - G')
        ax.set_title('Overestimation by micro-step (final checkpoint)')
        ax.legend(fontsize=8)
    _save(fig, out, 'P5_by_microstep', paper)


def p7_winrate(groups, ppo_eval, out, paper=False):
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.45) if paper else (9.0, 3.4), sharey=True)
    for ax, opp in zip(axes, ('seq_random', 'masked_random')):
        for algo in ('dqn', 'ddqn'):
            if algo in groups:
                # seeds are matched by checkpoint (transitions); x = median learner turns at that checkpoint
                per = []
                for info in groups[algo]:
                    ev = [d for d in load_evals(info['dir']) if opp in d['opponents']]   # final = the 2 M point
                    per.append({d['transitions'] // 1000 * 1000: (d['learner_turns'], d['opponents'][opp]['_mean']['win'])
                                for d in ev})
                common = sorted(c for c in set.intersection(*[set(p) for p in per]) if c > 0) if per else []
                if common:      # log x axis: the untrained checkpoint (0 turns) is left out
                    xs = np.array([np.median([p[c][0] for p in per]) for c in common]) / 1e6
                    _band(ax, xs, [np.array([p[c][1] for c in common]) for p in per], COLORS[algo], '-', NAMES[algo])
        if ppo_eval:
            per = ppo_eval.get(opp, {})
            if per:
                common = sorted(c for c in set.intersection(*[set(map(int, v)) for v in per.values()]) if c > 0)
                _band(ax, np.array(common) / 1e6,
                      [np.array([per[s][str(c)] for c in common]) for s in per], COLORS['ppo'], '-',
                      f"{NAMES['ppo']} (stochastic)")
            it_eq = ppo_eval.get('it_eq')
            if it_eq:
                x_eq = it_eq * 3840 / 1e6
                ax.axvline(x_eq, color=MUTED, lw=0.9, ls=':')
                ax.annotate('PPO-eq' if paper else 'PPO at the Q arms\'\nexperience (ppo_eq)', (x_eq, 0.05),
                            xytext=(4, 0), textcoords='offset points', fontsize=7.5 if paper else 7, color=INK2)
        ax.set_xscale('log')
        if paper:
            ax.set_title(f'against {opp}')
            _plain_log_ticks(ax.xaxis, [0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 4])
        else:
            ax.set_title(f'win rate vs {opp} (DQN/DDQN greedy)')
        ax.set_xlabel('learner turns (millions, log scale)')
        ax.set_ylim(-0.02, 1.02)
    axes[0].set_ylabel('win rate' if paper else 'win rate (mean over training maps)')
    handles, labels = axes[0].get_legend_handles_labels()
    if paper:       # what the lines are (medians, min-max, greedy or stochastic) is in the caption
        fig.legend(handles, labels, loc='outside lower center', ncol=3)
    else:
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        fig.legend(handles, labels, loc='lower center', ncol=3, fontsize=8, bbox_to_anchor=(0.5, 0.0),
                   title='median and min-max over seeds', title_fontsize=7.5)
    _save(fig, out, 'P7_win_rate', paper)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--runs', nargs='+', required=True)
    p.add_argument('--ppo-eval', default=None)
    p.add_argument('--out', required=True)
    p.add_argument('--paper', action='store_true',
                   help='report figures: printed size, 7-8 pt text, PDF only (out = assignment/report/media)')
    args = p.parse_args(argv)
    _style(args.paper)
    groups = by_algo(args.runs)
    out = Path(args.out)
    ppo = json.loads(Path(args.ppo_eval).read_text()) if args.ppo_eval and Path(args.ppo_eval).exists() else None
    p1_fig3(groups, out, args.paper)
    p2_delta(groups, out, args.paper)
    p3_sref(groups, out, args.paper)
    p4_batch_gap(groups, out, args.paper)
    p5_microstep(groups, out, args.paper)
    p6_legal_size(groups, out, args.paper)
    p7_winrate(groups, ppo, out, args.paper)
    print('figures written to', out)


if __name__ == '__main__':
    main()
