#!/usr/bin/env python3
"""从 E0 固定统计结果绘制论文主图：分组 IQM 与相邻方法 PoI。"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/robust_final_eval/summary.json"
OUT = ROOT / "aaa_latex/return_decomp_new/figures/e0_iqm_poi.pdf"
GROUPS = (("all12", "All 12 tasks"), ("dmc6", "DMC (6)"), ("h1_6", "H1Hand (6)"))
METHODS = (("mse", "MSE"), ("huber", "Huber"), ("mean_ce", "MeanCE"), ("c51", "C51"))
GAPS = (("huber_over_mse", "Huber−MSE"),
        ("mean_ce_over_huber", "MeanCE−Huber"),
        ("c51_over_mean_ce", "C51−MeanCE"))
COLORS = {"mse": "#657786", "huber": "#a06531", "mean_ce": "#247c6b", "c51": "#355da6"}


def main():
    data = json.loads(SOURCE.read_text())
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(5.5, 4.4))
    group_positions = np.arange(len(GROUPS))
    for method_index, (method, label) in enumerate(METHODS):
        offset = (method_index - 1.5) * 0.15
        for group_index, (key, _) in enumerate(GROUPS):
            record = data["aggregate"][key]["iqm"][method]
            estimate = record["estimate"]
            low, high = record["ci95"]
            top.errorbar(group_index + offset, estimate,
                         yerr=[[estimate - low], [high - estimate]],
                         fmt="o", markersize=5, capsize=2.2, linewidth=1.1,
                         color=COLORS[method], zorder=3,
                         label=label if group_index == 0 else None)
    for gap_index, (gap, label) in enumerate(GAPS):
        offset = (gap_index - 1) * 0.17
        challenger = gap.split("_over_")[0]
        for group_index, (key, _) in enumerate(GROUPS):
            record = data["aggregate"][key]["probability_of_improvement"][gap]
            estimate = record["estimate"]
            low, high = record["ci95"]
            bottom.errorbar(group_index + offset, estimate,
                            yerr=[[estimate - low], [high - estimate]],
                            fmt="o", markersize=5, capsize=2.2, linewidth=1.1,
                            color=COLORS[challenger], zorder=3,
                            label=label if group_index == 0 else None)
    for axis in (top, bottom):
        axis.set_xticks(group_positions, [title for _, title in GROUPS])
        axis.set_xlim(-0.5, 2.5)
        axis.grid(axis="y", color="#e2e2e2", linewidth=0.7, zorder=0)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(axis="both", labelsize=8)
    top.set_ylim(0.5, 1.0)
    bottom.set_ylim(0.0, 1.05)
    bottom.axhline(0.5, color="#888888", linestyle="--", linewidth=0.9, zorder=1)
    top.set_ylabel("IQM (return / 1000)", fontsize=9)
    bottom.set_ylabel("Probability of improvement", fontsize=9)
    top.legend(loc="upper center", bbox_to_anchor=(0.5, 1.23), ncol=4,
               fontsize=8, frameon=False, handletextpad=0.3, columnspacing=0.9)
    bottom.legend(loc="upper center", bbox_to_anchor=(0.5, 1.23), ncol=3,
                  fontsize=7.5, frameon=False, handletextpad=0.3, columnspacing=0.8)
    figure.subplots_adjust(left=0.16, right=0.99, top=0.91, bottom=0.10, hspace=0.67)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUT, bbox_inches="tight")
    plt.close(figure)
    print(OUT)


if __name__ == "__main__":
    main()
