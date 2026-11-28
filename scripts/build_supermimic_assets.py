#!/usr/bin/env python3
"""SuperMimic（基于世界模型的 actor–critic）迁移实验的论文图表。

数据：outputs/supermimic_5seed/summaries（服务器导出的五 seed 汇总，H=16/32 × MSE/MeanCE × seeds 0–4）。
输出：
- figures/supermimic.pdf：在线训练回报曲线（两个 horizon）与逐 seed 配对差值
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

# ---- 图：学习曲线 + 逐 seed 配对差值 ----
curves = {}
for r in csv.DictReader(open(SUM / "training_and_clean/learning_curves_by_seed.csv")):
    curves.setdefault((int(r["horizon"]), r["variant"], int(r["seed"])), []).append((int(r["iteration"]), float(r["smoothed_online_return"])))

fig, (axr, axd) = plt.subplots(1, 2, figsize=(A.TEXTWIDTH, 1.7), gridspec_kw=dict(wspace=.28))
col = {"mse": A.COLORS["mse"], "meance": A.COLORS["mean_ce"]}
ls = {16: "-", 32: (0, (3, 1.6))}
hcol = {16: A.COLORS["mean_ce"], 32: "#1F5A96"}
for H in (16, 32):
    xs = np.array([i for i, _ in sorted(curves[(H, "mse", 0)])]) / 1000
    ys = {v: np.array([[y for _, y in sorted(curves[(H, v, s)])] for s in SEEDS]) for v in ("mse", "meance")}
    for v in ("mse", "meance"):
        mm, ss = ys[v].mean(0), ys[v].std(0, ddof=1)
        axr.plot(xs, mm, color=col[v], lw=1.0, ls=ls[H])
        axr.fill_between(xs, mm - ss, mm + ss, color=col[v], alpha=.15, lw=0)
    d = ys["meance"] - ys["mse"]
    m, sd = d.mean(0), d.std(0, ddof=1)
    axd.plot(xs, m, color=hcol[H], lw=1.0, label=f"$H={H}$", zorder=3)
    axd.fill_between(xs, m - sd, m + sd, color=hcol[H], alpha=.18, lw=0, zorder=2)
from matplotlib.lines import Line2D
axr.legend(handles=[Line2D([], [], color=col["mse"], lw=1.2, label="MSE"),
                    Line2D([], [], color=col["meance"], lw=1.2, label="MeanCE"),
                    Line2D([], [], color="#555555", lw=1.0, ls="-", label="$H=16$"),
                    Line2D([], [], color="#555555", lw=1.0, ls=ls[32], label="$H=32$")],
           frameon=False, fontsize=6, loc="lower right", ncol=2, handlelength=1.8, columnspacing=.8)
axr.set_ylim(0, 45); axr.set_xlabel("Iteration (k)"); axr.set_ylabel("Online training return")
axr.set_title("(a) Training return", fontsize=8.2)
axd.axhline(0, color="#999999", lw=.6, ls="--", zorder=1)
axd.set_ylim(-4, 4.5); axd.set_xlabel("Iteration (k)"); axd.set_ylabel("MeanCE $-$ MSE")
axd.set_title("(b) Paired difference", fontsize=8.2)
axd.legend(frameon=False, fontsize=6.5, loc="upper right")
A.save(fig, "supermimic")
print(json.dumps({k: {H: round(v[H]["mean"], 4) for H in (16, 32)} for k, v in summary.items() if k != "interaction_16_minus_32"}, indent=1))
print({k: (round(v["mean"], 4), v["pos"]) for k, v in inter.items()})
