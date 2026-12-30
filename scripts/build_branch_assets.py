#!/usr/bin/env python3
"""检查点分支实验的论文图表（协议 experiments/branch/README.md）。

数据：outputs/theory_probe/branch_adam_curves_all.json（150k 分支：stall / rescue / 早起点）
      outputs/theory_probe/branch_adamlong_curves.json（400k 早起点分支）
定义：AUC = 分支内 10k 起每 10k 的 10 回合评估回报均值（早起点 10k–400k，晚起点与 rescue 10k–150k）；
      相对 AUC = 某损失 5 个分支种子的 AUC 均值 / MeanCE 5 个分支种子的 AUC 均值（均值之比）；
      起飞 = 分支终点回报 > 200。
输出：figures/training_ways.pdf，tables/branch_checkpoints.tex，tables/branch_window150.tex，
      outputs/theory_probe/branch_summary.json
"""
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import build_paper_assets as A
import build_schematics as S

ROOT = Path(__file__).resolve().parents[1]
D150 = json.loads((ROOT / "outputs/theory_probe/branch_adam_curves_all.json").read_text())
D400 = json.loads((ROOT / "outputs/theory_probe/branch_adamlong_curves.json").read_text())
D250 = json.loads((ROOT / "outputs/theory_probe/branch_rescue250_curves.json").read_text())   # Brier 检查点，MeanCE 与 Brier，250k
LOSSES = ("mean_ce", "cat_brier", "cat_huber")
# 原始训练中首次 10 回合评估回报 > 200 的步数（MeanCE seeds 4、6、8 均为 350k；Brier seeds 0、1、7 在 500k 内未起飞）
TAKEOFF = {("mean_ce", 4): 350_000, ("mean_ce", 6): 350_000, ("mean_ce", 8): 350_000}


def collect(data, prefix, horizon):
    out = defaultdict(list)
    for v in data.values():
        m = re.match(prefix + r"-(early|stall|rescue)-hw-s(\d+)-(\d+)k", v["stage"])
        if not m:
            continue
        c = {int(s): x for s, x in v["curve"].items()}
        auc = float(np.mean([c[s] for s in sorted(c) if 10_000 <= s <= horizon]))
        final = c.get(horizon + 1, c[max(s for s in c if s <= horizon + 1)])
        out[(m.group(1), int(m.group(2)), int(m.group(3)), v["variant"])].append((auc, final > 200))
    return out


def summarize(runs, kind, seed, start, losses=LOSSES):
    r = {}
    for l in losses:
        xs = runs[(kind, seed, start, l)]
        assert len(xs) == 5, (kind, seed, start, l, len(xs))
        r[l] = {"auc": float(np.mean([x[0] for x in xs])), "takeoff": int(sum(x[1] for x in xs))}
    for l in losses[1:]:
        r[l]["rel"] = r[l]["auc"] / r["mean_ce"]["auc"]
    return r


early400 = collect(D400, "branch-adamlong", 400_000)
b150 = collect(D150, "branch-adam", 150_000)
rows = []
for seed in (4, 6, 8):
    for start in (50, 100, 150):
        rows.append({"kind": "early", "seed": seed, "start": start, "window": "10k--400k",
                     **summarize(early400, "early", seed, start)})
LATE = {4: 250, 6: 300, 8: 200}
for seed, start in LATE.items():
    rows.append({"kind": "late", "seed": seed, "start": start, "window": "10k--150k",
                 "to_takeoff": TAKEOFF[("mean_ce", seed)] // 1000 - start, **summarize(b150, "stall", seed, start)})
for seed in (0, 1, 7):
    rows.append({"kind": "rescue", "seed": seed, "start": 250, "window": "10k--150k", **summarize(b150, "rescue", seed, 250)})
b250 = collect(D250, "branch-adamlong", 250_000)
for seed in (0, 1, 7):
    rows.append({"kind": "rescue250", "seed": seed, "start": 250, "window": "10k--250k", **summarize(b250, "rescue", seed, 250, LOSSES[:2])})
w150 = [{"seed": s, "start": k, **summarize(b150, "early", s, k)} for s in (4, 6, 8) for k in (50, 100, 150)]

# ---------------------------------------------------------------- 图：两种训练方式（设置示意；结果见 build_paper_figures.fig_loss 的 (d)）
W, H = A.TEXTWIDTH, 1.08
fig, ax = S.canvas(W, H)
mid = W / 2
LINES = (("mean_ce", "MeanCE"), ("cat_brier", "Brier"))


def run(x0, x1, y, c):
    ax.annotate("", (x1, y), (x0, y), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.5, shrinkA=0, shrinkB=0, mutation_scale=7), zorder=3)


def tag(x, y, m, lab):
    """末端的方法框，与图 2、3 同一画法。"""
    S.box(ax, x, y - .1, .58, .2, r"\textbf{%s}" % lab, color=A.COLORS[m], fc=S._tint(A.COLORS[m], .13), size=6.8, lw=.85)


ys, yc = (0.72, 0.38), 0.55
S.t(ax, mid / 2, H - 0.09, r"(a) From scratch", 8.2)
for (m, lab), y in zip(LINES, ys):
    ax.plot([0.22], [y], marker="o", ms=4, mfc="white", mec=A.COLORS[m], mew=1.1, zorder=4)
    run(0.25, 1.6, y, A.COLORS[m]); tag(1.6, y, m, lab)
S.t(ax, 1.2, 0.14, "the loss differs from the first step", 6.6, S.MUTED)
S.vsep(ax, mid - 0.08, 0.05, H - 0.02)
S.t(ax, mid * 1.5, H - 0.09, r"(b) From a common checkpoint", 8.2)
x0, xc = mid + 0.12, mid + 1.0
ax.plot([x0], [yc], marker="o", ms=4, mfc="white", mec="#777777", mew=1.1, zorder=4)
ax.plot([x0 + .03, xc], [yc] * 2, color="#777777", lw=1.5, zorder=2)
xm = (x0 + xc) / 2 + .06
ax.text(xm - .03, yc - .12, "MeanCE", color=A.COLORS["mean_ce"], fontsize=7, ha="right", va="center")
ax.text(xm, yc - .12, "/", color="#777777", fontsize=7, ha="center", va="center")
ax.text(xm + .03, yc - .12, "Brier", color=A.COLORS["cat_brier"], fontsize=7, ha="left", va="center")
for (m, lab), y in zip(LINES, ys):
    u = np.linspace(0, 1, 60)                       # 平滑分开，再水平进入方法框
    ax.plot(xc + .5 * u, yc + (y - yc) * (3 * u ** 2 - 2 * u ** 3), color=A.COLORS[m], lw=1.5, zorder=2, solid_capstyle="round")
    run(xc + .49, xc + .92, y, A.COLORS[m]); tag(xc + .92, y, m, lab)
ax.plot([xc], [yc], marker="s", ms=5.5, color="#333333", zorder=5)
ax.text(xc + .04, yc + .13, "checkpoint", fontsize=6.8, color="#333333", ha="right", va="center")
S.t(ax, x0 + .43, 0.14, "same actor and critics", 6.6, S.MUTED)
S.t(ax, xc + .8, 0.14, "only the loss differs", 6.6, S.MUTED)
A.save(fig, "training_ways")

# ---------------------------------------------------------------- 表
def cell(r, l):
    return f"${r[l]['auc']:.1f}$ ({r[l]['takeoff']}/5)" if l in r else "--"


lines = [r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
         r"Checkpoint & AUC window & MeanCE & Brier & Cat-Huber & Brier/CE & Cat-Huber/CE \\", r"\midrule"]
groups = (("early", "Early MeanCE checkpoints"), ("late", "Late MeanCE checkpoints"), ("rescue", "Brier checkpoints"), ("rescue250", "Brier checkpoints, longer training"))
for kind, title in groups:
    lines.append(r"\multicolumn{7}{@{}l}{\textit{%s}} \\" % title)
    for r in rows:
        if r["kind"] != kind:
            continue
        src = "Brier" if kind == "rescue" else "MeanCE"
        extra = f" ({r['to_takeoff']}k before takeoff)" if kind == "late" else ""
        lines.append(f"seed {r['seed']} @{r['start']}k{extra} & {r['window']} & {cell(r, 'mean_ce')} & {cell(r, 'cat_brier')} & "
                     f"{cell(r, 'cat_huber')} & {100 * r['cat_brier']['rel']:.0f}\\% & " + (f"{100 * r['cat_huber']['rel']:.0f}\\%" if "cat_huber" in r else "--") + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
(A.TAB / "branch_checkpoints.tex").write_text("\n".join(lines) + "\n")

lines = [r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
         r"Checkpoint & MeanCE & Brier & Cat-Huber & Brier/CE & Cat-Huber/CE \\", r"\midrule"]
for r in w150:
    lines.append(f"seed {r['seed']} @{r['start']}k & {cell(r, 'mean_ce')} & {cell(r, 'cat_brier')} & {cell(r, 'cat_huber')} & "
                 f"{100 * r['cat_brier']['rel']:.0f}\\% & {100 * r['cat_huber']['rel']:.0f}\\% \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
(A.TAB / "branch_window150.tex").write_text("\n".join(lines) + "\n")

summary = {"rows": rows, "window150": w150}
for kind in ("early", "late"):
    sel = [r for r in rows if r["kind"] == kind]
    summary[kind] = {l: {"takeoff": sum(r[l]["takeoff"] for r in sel), "n": 5 * len(sel),
                         "rel_median": float(np.median([r[l]["rel"] for r in sel])) if l != "mean_ce" else None}
                     for l in LOSSES}
(ROOT / "outputs/theory_probe/branch_summary.json").write_text(json.dumps(summary, indent=1))
print(json.dumps({k: summary[k] for k in ("early", "late")}, indent=1))
