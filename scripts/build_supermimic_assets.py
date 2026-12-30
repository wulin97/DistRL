#!/usr/bin/env python3
"""SuperMimic（基于世界模型的 actor–critic）迁移实验的论文图表。

数据：outputs/supermimic_5seed/summaries（服务器导出的五 seed 汇总，H=16/32 × MSE/MeanCE × seeds 0–4）。
输出：
- tables/supermimic.tex：配对差值表（附录）
- outputs/supermimic_5seed/paper_summary.json
统计单位是训练 seed；动作与 RSI 回合是重复评估，不算额外 seed。
"""
import csv
import json
import math
import statistics as st
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import build_paper_assets as A

ROOT = Path(__file__).resolve().parents[1]
SUM = ROOT / "outputs/supermimic_5seed/summaries"
SEEDS = range(5)


def paired(H, scope, metric):
    rows = [r for r in csv.DictReader(open(SUM / "training_and_clean/paired_effects_by_seed.csv"))
            if r["horizon"] == str(H) and r["scope"] == scope and r["metric"] == metric]
    return [float(r["delta"]) for r in sorted(rows, key=lambda r: int(r["seed"]))]


def fixed(H, step, key):
    d = {(r["variant"], int(r["seed"])): float(r[key]) for r in csv.DictReader(open(SUM / f"h{H}_at_{step}/summary.csv"))}
    return [d[("meance", s)] - d[("mse", s)] for s in SEEDS]


def rsi(H, cond, key):
    d = {(r["variant"], int(r["seed"])): float(r[key]) for r in csv.DictReader(open(SUM / "rsi/summary_by_seed.csv"))
         if r["horizon"] == str(H) and r["condition"] == cond}
    return [d[("meance", s)] - d[("mse", s)] for s in SEEDS]


def stats(v):
    m, sd = st.mean(v), st.stdev(v)
    return {"mean": m, "sd": sd, "t": m / (sd / math.sqrt(len(v))), "pos": sum(x > 0 for x in v), "neg": sum(x < 0 for x in v),
            "seeds": v}


ROWS = [  # (标签, 取数函数, 小数位, 越高越好)
    ("Online training return, AUC 1k--100k", lambda H: paired(H, "online_auc_1000_99999", "Train/mean_reward"), 2, True),
    ("Body-position error, AUC 1k--100k", lambda H: paired(H, "online_auc_1000_99999", "Metrics/motion/error_body_pos"), 4, False),
    ("Full-motion normalized return, 100k", lambda H: fixed(H, 100000, "mean_normalized_return"), 3, True),
    ("Full-motion completion rate, 100k", lambda H: fixed(H, 100000, "completion_rate"), 3, True),
    ("Full-motion tracking gap, 100k", lambda H: fixed(H, 100000, "mean_tracking_gap"), 3, False),
    ("RSI normalized return, clean", lambda H: rsi(H, "clean_rsi", "mean_normalized_return"), 3, True),
    ("RSI normalized return, perturbed", lambda H: rsi(H, "perturbed_rsi", "mean_normalized_return"), 3, True),
]

summary = {}
lines = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
         r" & \multicolumn{2}{c}{$H=16$} & \multicolumn{2}{c}{$H=32$} \\", r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
         r"MeanCE $-$ MSE & mean $\pm$ SD & better & mean $\pm$ SD & better \\", r"\midrule"]
for label, fn, dig, higher in ROWS:
    cells = [label]
    summary[label] = {}
    for H in (16, 32):
        s = stats(fn(H))
        summary[label][H] = s
        better = s["pos"] if higher else s["neg"]
        cells += [f"${s['mean']:+.{dig}f}\\pm{s['sd']:.{dig}f}$", f"{better}/5"]
    lines.append(" & ".join(cells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
(A.TAB / "supermimic.tex").write_text("\n".join(lines) + "\n")

# 预先写定的交互项：Δ16 − Δ32（逐 seed）
inter = {}
for label, fn, dig, higher in ROWS[:3]:
    inter[label] = stats([a - b for a, b in zip(fn(16), fn(32))])
summary["interaction_16_minus_32"] = inter
(ROOT / "outputs/supermimic_5seed/paper_summary.json").write_text(json.dumps(summary, indent=1))

# 图 supermimic.pdf 由 build_paper_figures.py 的 fig_supermimic() 生成
print(json.dumps({k: {H: round(v[H]["mean"], 4) for H in (16, 32)} for k, v in summary.items() if k != "interaction_16_minus_32"}, indent=1))
print({k: (round(v["mean"], 4), v["pos"]) for k, v in inter.items()})
