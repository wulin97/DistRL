#!/usr/bin/env python3
"""Render README learning curves with a shared style and four tasks per row.

Inputs: the paper's learning_curve_data.json and the SAC archive's curves.json.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import numpy as np

COLORS = {'mse': '#8C8C8C', 'huber': '#E69F00', 'cat_huber': '#7B2D8E', 'cat_brier': '#9B9C2D',
          'mean_ce': '#C73E1D', 'c51': '#3182BD'}
LABELS = {'mse': 'MSE', 'huber': 'Huber', 'cat_huber': 'Cat-Huber', 'cat_brier': 'Brier',
          'mean_ce': 'MeanCE', 'c51': 'C51'}


def title(task):
    if task.startswith('dm_control/'):
        return 'DMC / ' + task.split('/')[1].removesuffix('-v0').replace('-', ' ').title()
    return 'H1 / ' + task.removeprefix('h1hand-').removesuffix('-v0').replace('_', ' ').title()


def render(data, methods, destination):
    rows = (len(data) + 3) // 4
    fig, axes = plt.subplots(rows, 4, figsize=(12, 2.6 * rows + .45), squeeze=False)
    for index, (task, runs) in enumerate(data.items()):
        ax = axes.flat[index]
        for method in methods:
            curves = runs[method]
            steps = sorted(set.intersection(*(set(map(int, c)) for c in curves)))
            assert len(curves) > 1 and len(steps) > 1, (task, method)
            values = np.array([[c[str(step)] for step in steps] for c in curves]) / 1000
            assert np.isfinite(values).all(), (task, method)
            mean, sd = values.mean(axis=0), values.std(axis=0, ddof=1)
            x = np.array(steps) / 1e6
            ax.plot(x, mean, color=COLORS[method], label=LABELS[method], lw=1.8)
            ax.fill_between(x, mean - sd, mean + sd, color=COLORS[method], alpha=.15, lw=0)
        ax.set_title(title(task), pad=8)
        ax.set_xlim(0, max(steps) / 1e6)
        ax.set_xlabel('Vector steps (M)')
        if index % 4 == 0:
            ax.set_ylabel('Evaluation return / 1,000')
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.xaxis.set_major_formatter(StrMethodFormatter('{x:g}'))
        ax.yaxis.set_major_formatter(StrMethodFormatter('{x:g}'))
    for ax in axes.flat[len(data):]:
        ax.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=len(methods), frameon=False,
               bbox_to_anchor=(.5, 1), handlelength=2.3, columnspacing=2)
    fig.tight_layout(rect=(0, 0, 1, 1 - .35 / fig.get_figheight()), h_pad=1.8, w_pad=1.4)
    fig.savefig(destination, dpi=220, facecolor='white')
    plt.close(fig)
    print(f'{destination}: {len(data)} tasks, {rows} rows × 4 columns')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--td3-curves', type=Path, required=True)
    parser.add_argument('--sac-curves', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path,
                        default=Path(__file__).resolve().parents[1] / 'docs/assets')
    args = parser.parse_args()
    plt.rcParams.update({
        'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'font.size': 11,
        'axes.titlesize': 12, 'axes.labelsize': 11, 'legend.fontsize': 12,
        'axes.linewidth': .7, 'axes.grid': True, 'axes.axisbelow': True,
        'grid.color': '#dddddd', 'grid.linewidth': .6,
        'xtick.direction': 'in', 'ytick.direction': 'in',
        'xtick.top': True, 'ytick.right': True,
    })
    args.output_dir.mkdir(parents=True, exist_ok=True)
    td3 = json.loads(args.td3_curves.read_text())
    td3 = {task: {method: [r['curve'] for r in records]
                  for method, records in methods.items()} for task, methods in td3.items()}
    render(td3, ['mse', 'huber', 'cat_huber', 'mean_ce', 'c51'], args.output_dir / 'td3-learning-curves.png')
    archive = json.loads(args.sac_curves.read_text())
    sac = {}
    for task in sorted({r['job']['env_id'] for r in archive.values()}):
        end = 500_000 if task.startswith('dm_control/') else 1_000_000
        sac[task] = {}
        for method in ['huber', 'cat_brier', 'mean_ce', 'c51']:
            runs = sorted((r for r in archive.values()
                           if r['job']['env_id'] == task and r['job']['variant'] == method),
                          key=lambda r: r['job']['seed'])
            assert [r['job']['seed'] for r in runs] == list(range(5)), (task, method)
            sac[task][method] = [{k: v for k, v in r['curve'].items()
                                  if 50_000 <= int(k) <= end} for r in runs]
    render(sac, ['huber', 'cat_brier', 'mean_ce', 'c51'],
           args.output_dir / 'sac-learning-curves.png')


if __name__ == '__main__':
    main()
