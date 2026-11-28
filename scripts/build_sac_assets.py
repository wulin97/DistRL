#!/usr/bin/env python3
"""SAC attribution tables and learning curves, in the paper's shared style.

Inputs: outputs/sac_analysis/summary.json (written by analyze_sac_backbone.py) and the per-run
evaluation curves in data/sac/<suite>/<task>/appg_results/curves.json (scripts/download_data.py --algorithm sac --all).
Outputs: paper/tables/sac_auc.tex, paper/tables/sac_differences.tex, paper/figures/sac_learning_curves.pdf
"""
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import build_paper_assets as A

ROOT = Path(__file__).resolve().parents[1]
summary = json.loads((ROOT / "outputs/sac_analysis/summary.json").read_text())
export = {}
for f in sorted((ROOT / "data/sac").glob("*/*/appg_results/curves.json")):
    export.update(json.loads(f.read_text()))
assert export, "No SAC curves found; run scripts/download_data.py --algorithm sac --all"

TASKS = [("dm_control/humanoid-walk-v0", "Humanoid-Walk"), ("dm_control/humanoid-run-v0", "Humanoid-Run"),
         ("h1hand-walk-v0", "H1-Walk"), ("h1hand-slide-v0", "H1-Slide")]
VARIANTS = ["huber", "cat_brier", "mean_ce", "c51"]
NAMES = {"huber": "Huber", "cat_brier": "Brier", "mean_ce": "MeanCE", "c51": "C51"}

# ---- 表 1：协议 AUC，均值 ± SD，每行最高均值加粗 ----
prim = summary["protocol_primary"]
lines = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
         "Task & " + " & ".join(NAMES[v] for v in VARIANTS) + r" \\", r"\midrule"]
for task, label in TASKS:
    best = max(VARIANTS, key=lambda v: prim[task][v]["mean"])
    cells = []
    for v in VARIANTS:
        m, sd = prim[task][v]["mean"], prim[task][v]["sd"]
        core = f"\\mathbf{{{m:.1f}}}" if v == best else f"{m:.1f}"
        cells.append(f"${core}$\\,{{\\scriptsize$\\pm{sd:.1f}$}}")
    lines.append(label + " & " + " & ".join(cells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
(A.TAB / "sac_auc.tex").write_text("\n".join(lines) + "\n")

# ---- 表 2：配对对比与 bootstrap 区间，区间不含 0 时加粗 ----
comp = summary["protocol_primary_comparisons"]
KEYS = [("mean_ce minus huber", r"MeanCE $-$ Huber"), ("mean_ce minus cat_brier", r"MeanCE $-$ Brier"),
        ("c51 minus mean_ce", r"C51 $-$ MeanCE")]


def cell(e):
    est, (lo, hi) = e["delta"], e["ci95"]
    core = f"{est:+.1f}"
    if lo > 0 or hi < 0:
        core = f"\\mathbf{{{core}}}"
    return f"${core}$\\,{{\\scriptsize$[{lo:+.1f},{hi:+.1f}]$}}"


lines = [r"\begin{tabular}{@{}lrrr@{}}", r"\toprule", "Task & " + " & ".join(l for _, l in KEYS) + r" \\", r"\midrule"]
for task, label in TASKS:
    lines.append(label + " & " + " & ".join(cell(comp[k][task]) for k, _ in KEYS) + r" \\")
lines.append(r"\midrule")
lines.append(r"Task mean & " + " & ".join(cell(comp[k]["fixed_task_mean"]) for k, _ in KEYS) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
(A.TAB / "sac_differences.tex").write_text("\n".join(lines) + "\n")

# ---- 图：四个任务的评估学习曲线（与 TD3 曲线同一网格样式） ----
panels = []
for task, label in TASKS:
    end = 500_000 if task.startswith("dm_control") else 1_000_000
    steps = np.arange(50_000, end + 1, 50_000)
    d = {}
    for v in VARIANTS:
        runs = sorted([r for r in export.values() if r["job"]["env_id"] == task and r["job"]["variant"] == v],
                      key=lambda r: r["job"]["seed"])
        a = np.array([[r["curve"][str(t)] for t in steps] for r in runs]) / 1000
        m, sd = a.mean(0), a.std(0, ddof=1)
        d[v] = (steps / 1e6, m, m - sd, m + sd)
    panels.append((A.curve_title(task), d))
A.curve_grid(panels, VARIANTS, "sac_learning_curves", "Steps (M)")
print("SAC assets written")
