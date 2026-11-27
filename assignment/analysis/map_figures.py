"""Figures of the maps' starting positions: M1 the 8 training maps, M2 (parts a and b) the 18 maps of tournament T2.

    python -m assignment.analysis.map_figures --out assignment/results/figures            # PNG + PDF
    python -m assignment.analysis.map_figures --out assignment/report/media --paper       # report size, PDF only

Drawn with the research project's parallel_risk/env/map_viz.py, unchanged. Each territory is a node: blue
circles start with seat 0, red squares with seat 1 (the shape repeats the colour, for greyscale print and
colour-vision deficiency). Grey lines are adjacencies; dashed dark lines join territories of different owners
at the start, the opening front line. Each bonus region is a shaded area labelled with its income bonus ("+4");
map_viz would add the region's name, which the report never uses. Every territory starts with three troops, which
M1 prints inside the nodes.

The research maps keep their hand-authored layouts from map_viz.py; the five maps new in this study get theirs
here. M1 draws all eight training maps at one scale, so node and label sizes compare across panels; M2 scales
each map to its panel, since the maps range from 8 to 30 territories.
"""
import argparse
import math
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import assignment.maps  # noqa: F401,E402  (registers the five new maps)
from assignment.config import TRAIN_MAPS, T2_MAPS  # noqa: E402
from experiments.aggregate_seeds import size_bucket  # noqa: E402
from parallel_risk.env import map_viz as mv  # noqa: E402
from parallel_risk.env.map_config import MapRegistry  # noqa: E402

TEXT_WIDTH = 6.5            # report text width (in); figures are included at 100%
START_TROOPS = 3
H = math.sqrt(3) / 2

# Layouts of the new maps (assignment/maps.py), seat 0 on the top or the left like the research layouts.
NEW_LAYOUTS = {
    'a_tri_3': lambda: {0: (0.0, H), 1: (-0.5, 0.0), 2: (0.5, 0.0)},
    'a_line_3': lambda: {0: (-1.0, 0.0), 1: (0.0, 0.0), 2: (1.0, 0.0)},
    'a_ring_4': lambda: {0: (0.0, 1.0), 1: (1.0, 1.0), 2: (1.0, 0.0), 3: (0.0, 0.0)},
    'a_line_4': lambda: {0: (0.0, 0.0), 1: (1.0, 0.0), 2: (2.0, 0.0), 3: (3.0, 0.0)},
    'a_bowtie_5': lambda: {0: (-H, 0.5), 1: (-H, -0.5), 2: (0.0, 0.0), 3: (H, 0.5), 4: (H, -0.5)},
}
mv._LAYOUTS.update(NEW_LAYOUTS)

# map_viz labels a region "<name>  +<bonus>". The names are arbitrary identifiers that the report never uses, and
# at print size the long ones cannot find clear space, so the figures label each region with its bonus only.
_draw_region_named = mv._draw_region


def _draw_region_bonus(ax, cfg, pos, nodes, color, radius, label, grid, clearance):
    return _draw_region_named(ax, cfg, pos, nodes, color, radius, '+' + label.rsplit('+', 1)[1], grid, clearance)


mv._draw_region = _draw_region_bonus

BUCKET_NAMES = {'small (6-12)': 'small, 8-12 territories', 'medium (16-22)': 'medium, 16-22 territories',
                'large (28-30)': 'large, 28-30 territories'}


def _style(paper):
    plt.rcParams.update({'font.family': 'sans-serif', 'figure.facecolor': mv.SURFACE,
                         'savefig.facecolor': mv.SURFACE, 'pdf.fonttype': 42})


def _extent(pos):
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    return min(xs), max(xs), min(ys), max(ys)


def _limits(pos, pad, aspect):
    """Axis limits holding the map plus `pad` on every side, widened to the panel's aspect (height / width)."""
    x0, x1, y0, y1 = _extent(pos)
    w, h = x1 - x0 + 2 * pad, y1 - y0 + 2 * pad
    if h / w < aspect:
        h = w * aspect
    else:
        w = h / aspect
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return (cx - w / 2, cx + w / 2), (cy - h / 2, cy + h / 2)


def _label_size(fontsize, panel_w_in, xlim):
    """Set map_viz's region-label size, and its width per character in data units at this panel's scale,
    so the label placer keeps whole labels clear of nodes, edges and other labels."""
    inches_per_unit = panel_w_in / (xlim[1] - xlim[0])
    mv.LABEL_FONTSIZE = fontsize
    mv.LABEL_CHAR_W = fontsize * 0.58 / 72 / inches_per_unit


def _rotate_left(pos):
    """Quarter turn counter-clockwise: a north-south map lies east-west, with the top (seat 0) on the left."""
    return {i: (-y, x) for i, (x, y) in pos.items()}


def _title(name, cfg):
    return f'{name}  ·  {cfg.n_territories} territories'


def _legend(fig, paper, y):
    handles = [
        Line2D([], [], marker='o', linestyle='none', markersize=6.5 if paper else 9,
               markerfacecolor=mv.OWNER_COLORS[0], markeredgecolor=mv.SURFACE, label='seat 0 starts'),
        Line2D([], [], marker='s', linestyle='none', markersize=6 if paper else 8.5,
               markerfacecolor=mv.OWNER_COLORS[1], markeredgecolor=mv.SURFACE, label='seat 1 starts'),
        Line2D([], [], color=mv.FRONT_LINE_COLOR, linewidth=1.6, linestyle=(0, (4, 2.5)),
               label='front line at the start'),
        Line2D([], [], color=mv.EDGE_COLOR, linewidth=1.2, label='adjacency'),
        Patch(facecolor=mv.REGION_COLORS[0], alpha=0.15, edgecolor=mv.REGION_COLORS[0],
              label='bonus region (+income bonus)'),
    ]
    leg = fig.legend(handles=handles, loc='lower center', ncol=5, frameon=False,
                     fontsize=7 if paper else 9, handletextpad=0.5, columnspacing=1.4,
                     bbox_to_anchor=(0.5, y))
    for t in leg.get_texts():
        t.set_color(mv.INK_SECONDARY)


PREVIEW = False             # --preview: also a PNG of the paper-size figure, to look at it without a PDF viewer


def _save(fig, out, name, paper):
    out.mkdir(parents=True, exist_ok=True)
    if paper:
        fig.savefig(out / f'{name}.pdf')
        if PREVIEW:
            fig.savefig(out / f'{name}.preview.png', dpi=220)
    else:
        for ext in ('png', 'pdf'):
            fig.savefig(out / f'{name}.{ext}', dpi=200)
    plt.close(fig)
    print(f'wrote {name}')


def m1_training(out, paper):
    """The 8 training maps in two rows of four, all at one scale."""
    names = list(TRAIN_MAPS)
    cfgs = {n: MapRegistry.get(n) for n in names}
    pos = {n: mv.layout_for(n, cfgs[n]) for n in names}
    pad = mv.BLOB_R + 0.75
    half_w = max((x1 - x0) / 2 for x0, x1, _, _ in map(_extent, pos.values())) + pad
    half_h = max((y1 - y0) / 2 for _, _, y0, y1 in map(_extent, pos.values())) + pad
    cols, rows = 4, 2
    width = TEXT_WIDTH if paper else 12.0
    panel_w = width / cols
    panel_h = panel_w * half_h / half_w
    title_h, legend_h = (0.22, 0.32) if paper else (0.4, 0.5)
    height = rows * (panel_h + title_h) + legend_h
    fig = plt.figure(figsize=(width, height))
    for k, n in enumerate(names):
        r, c = divmod(k, cols)
        bottom = height - (r + 1) * (panel_h + title_h)
        ax = fig.add_axes([c * panel_w / width, bottom / height, panel_w / width, panel_h / height])
        ax.set_facecolor(mv.SURFACE)
        x0, x1, y0, y1 = _extent(pos[n])
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        xlim, ylim = (cx - half_w, cx + half_w), (cy - half_h, cy + half_h)
        _label_size(6.5 if paper else 8.5, panel_w, xlim)
        mv.draw_map(n, cfgs[n], ax, pos=pos[n], show_labels=False)
        for node, (x, y) in pos[n].items():
            ax.text(x, y, str(START_TROOPS), ha='center', va='center', fontsize=6 if paper else 8,
                    color='white', fontweight='bold', zorder=5)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_autoscale_on(False)
        fig.text((c + 0.5) * panel_w / width, (bottom + panel_h + title_h * 0.35) / height, _title(n, cfgs[n]),
                 ha='center', va='center', fontsize=7.5 if paper else 10, color=mv.INK)
    _legend(fig, paper, 0.0)
    _save(fig, out, 'M1_training_maps', paper)


def m2_test(out, paper):
    """The 18 maps of T2 in two figures of nine (a page holds six rows of panels only without a caption)."""
    names = list(T2_MAPS)
    _test_grid(names[:9], out, 'M2_test_maps_a', paper)
    _test_grid(names[9:], out, 'M2_test_maps_b', paper)


def _test_grid(names, out, fname, paper):
    """Maps in three columns, each scaled to its panel, in T2's order (by size bucket).
    Maps drawn taller than wide (the corridors) are turned a quarter, which leaves every adjacency as it is."""
    cfgs = {n: MapRegistry.get(n) for n in names}
    cols = 3
    rows = math.ceil(len(names) / cols)
    width = TEXT_WIDTH if paper else 13.0
    panel_w = width / cols
    aspect = 0.70
    panel_h = panel_w * aspect
    title_h, legend_h = (0.24, 0.3) if paper else (0.45, 0.5)
    height = rows * (panel_h + title_h) + legend_h
    fig = plt.figure(figsize=(width, height))
    for k, n in enumerate(names):
        r, c = divmod(k, cols)
        bottom = height - (r + 1) * (panel_h + title_h)
        ax = fig.add_axes([c * panel_w / width, bottom / height, panel_w / width, panel_h / height])
        ax.set_facecolor(mv.SURFACE)
        pos = mv.layout_for(n, cfgs[n])
        x0, x1, y0, y1 = _extent(pos)
        if (y1 - y0) > 1.3 * (x1 - x0):
            pos = _rotate_left(pos)
        xlim, ylim = _limits(pos, pad=1.35, aspect=aspect)
        _label_size(6 if paper else 8.5, panel_w, xlim)
        mv.draw_map(n, cfgs[n], ax, pos=pos, show_labels=False)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_autoscale_on(False)
        bucket = BUCKET_NAMES[size_bucket(cfgs[n].n_territories)].split(',')[0]
        fig.text((c + 0.5) * panel_w / width, (bottom + panel_h + title_h * 0.35) / height,
                 f'{_title(n, cfgs[n])}  ·  {bucket}', ha='center', va='center',
                 fontsize=7 if paper else 10, color=mv.INK)
    _legend(fig, paper, 0.0)
    _save(fig, out, fname, paper)


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--out', required=True)
    p.add_argument('--paper', action='store_true', help='report size (text width 6.5 in), PDF only')
    p.add_argument('--only', choices=('M1', 'M2'), default=None)
    p.add_argument('--preview', action='store_true', help='with --paper, also write <name>.preview.png')
    args = p.parse_args()
    global PREVIEW
    PREVIEW = args.preview
    _style(args.paper)
    out = Path(args.out)
    if args.only in (None, 'M1'):
        m1_training(out, args.paper)
    if args.only in (None, 'M2'):
        m2_test(out, args.paper)


if __name__ == '__main__':
    main()
