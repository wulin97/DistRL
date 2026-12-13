#!/usr/bin/env python3
"""检查点分支实验的论文图表（协议 experiments/branch/README.md）。

数据：outputs/theory_probe/branch_adam_curves_all.json（150k 分支：stall / rescue / 早起点）
      outputs/theory_probe/branch_adamlong_curves.json（400k 早起点分支）
定义：AUC = 分支内 10k 起每 10k 的 10 回合评估回报均值（早起点 10k–400k，晚起点与 rescue 10k–150k）；
      相对 AUC = 某损失 5 个分支种子的 AUC 均值 / MeanCE 5 个分支种子的 AUC 均值（均值之比）；
      起飞 = 分支终点回报 > 200。
输出：figures/branch_stages.pdf，tables/branch_checkpoints.tex，tables/branch_window150.tex，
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


def summarize(runs, kind, seed, start):
    r = {}
    for l in LOSSES:
        xs = runs[(kind, seed, start, l)]
        assert len(xs) == 5, (kind, seed, start, l, len(xs))
        r[l] = {"auc": float(np.mean([x[0] for x in xs])), "takeoff": int(sum(x[1] for x in xs))}
    for l in ("cat_brier", "cat_huber"):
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
w150 = [{"seed": s, "start": k, **summarize(b150, "early", s, k)} for s in (4, 6, 8) for k in (50, 100, 150)]

# ---------------------------------------------------------------- 图（风格同梯度路由示意图）
W, H = A.TEXTWIDTH, 2.05
fig, ax = S.canvas(W, H)
DASH = (0, (3, 2))
S.t(ax, 1.22, H - 0.1, r"\textbf{(a) Branching from a matched checkpoint}", 7.6)
S.box(ax, 0.05, 0.42, 1.2, 1.3, fc="white", ec=S.SEP, lw=0.6, ls=DASH, z=0)
S.t(ax, 0.65, 1.62, r"\textit{checkpoint}", 6.2, S.MUTED)
S.box(ax, 0.15, 1.17, 1.0, 0.3, r"actor $\pi_\phi$", fc=S.GRAYF, size=6.5)
S.box(ax, 0.15, 0.62, 0.42, 0.4, "trunk\n" + r"$h_\omega$", fc=S.BLUE, size=6.5)
S.box(ax, 0.73, 0.62, 0.42, 0.4, "head\n" + r"$\psi$", fc=S.ORANGE, size=6.5)
S.arr(ax, 0.57, 0.82, 0.73, 0.82, ms=5)
S.t(ax, 0.65, 0.51, r"\textit{+ target networks}", 5.9, S.MUTED)
arms = (("mean_ce", r"CE on $\phi(y)$", 1.42), ("cat_brier", r"Brier on $\phi(y)$", 0.98),
        ("cat_huber", r"$\mathrm{Huber}(\mathbf{v}^{\!\top} p-y)$", 0.54))
for loss, lab, y in arms:
    S.arr(ax, 1.25, 0.98, 1.56, y, ms=5)
    S.box(ax, 1.56, y - 0.15, 0.86, 0.3, lab, fc="white", ec=S.GRAD, ls=DASH, size=6.0)
    S.t(ax, 1.99, y + 0.22, r"\textbf{%s}" % A.NAMES[loss], 6.2, A.COLORS[loss])
S.t(ax, 1.22, 0.16, r"\textit{replay and optimizer reset; 150k or 400k online steps}", 5.9, S.MUTED)
S.vsep(ax, 2.5, 0.05, H - 0.05)
S.t(ax, 3.82, H - 0.1, r"\textbf{(b) Relative learning by starting stage}", 7.6)
axb = fig.add_axes([2.92 / W, 0.36 / H, 2.12 / W, 1.42 / H])
X = {"50": 0.0, "100": 1.0, "150": 2.0, "late": 3.35}
off = {"cat_brier": -0.12, "cat_huber": 0.12}
jit = {4: -0.06, 6: 0.0, 8: 0.06}
axb.axvspan(2.68, 3.9, color=S.GRAYF, lw=0, zorder=0)
axb.axhline(100, color=A.COLORS["mean_ce"], lw=0.9, ls=(0, (4, 2)), zorder=1)
axb.text(1.0, 103, r"\textbf{MeanCE}", color=A.COLORS["mean_ce"], fontsize=6.2, ha="center", va="bottom")
for l in ("cat_brier", "cat_huber"):
    mk = A.MARKERS[l]
    means = []
    for key in ("50", "100", "150", "late"):
        sel = [r for r in rows if (r["kind"] == "early" and str(r["start"]) == key) or (key == "late" and r["kind"] == "late")]
        vals = [100 * r[l]["rel"] for r in sel]
        axb.scatter([X[key] + off[l] + jit[r["seed"]] for r in sel], vals, s=10, marker=mk, color=A.COLORS[l],
                    alpha=0.45, lw=0, zorder=3)
        means.append(np.mean(vals))
    xs_ = [X[k] + off[l] for k in ("50", "100", "150")]
    axb.plot(xs_, means[:3], color=A.COLORS[l], lw=1.2, zorder=4)
    axb.plot(xs_ + [X["late"] + off[l]], means, color=A.COLORS[l], lw=0, marker=mk, ms=4.4, zorder=5, label=A.NAMES[l])
for r in rows:
    if r["kind"] == "late":
        axb.annotate(r"$-%d$k" % r["to_takeoff"], (X["late"] + off["cat_huber"] + jit[r["seed"]], 100 * r["cat_huber"]["rel"]),
                     xytext=(4, 0), textcoords="offset points", fontsize=5.4, color=A.COLORS["cat_huber"], va="center")
axb.set_xticks([X[k] for k in ("50", "100", "150", "late")]); axb.set_xticklabels(["50k", "100k", "150k", "late"])
axb.set_xlim(-0.45, 3.9); axb.set_ylim(-6, 112); axb.set_yticks([0, 25, 50, 75, 100])
axb.set_ylabel(r"AUC vs.\ MeanCE (\%)", fontsize=6.6, labelpad=1.5)
axb.set_xlabel("Starting checkpoint", fontsize=6.6, labelpad=1.5)
axb.tick_params(labelsize=6.3, pad=2); axb.grid(axis="x", visible=False)
axb.legend(loc="center left", bbox_to_anchor=(0.0, 0.6), fontsize=6.0, frameon=False, handlelength=1.0,
           handletextpad=0.4, borderaxespad=0.2)
A.save(fig, "branch_stages")

# ---------------------------------------------------------------- 表
def cell(r, l):
    return f"${r[l]['auc']:.1f}$ ({r[l]['takeoff']}/5)"


lines = [r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
         r"Checkpoint & AUC window & MeanCE & Brier & Cat-Huber & Brier/CE & Cat-Huber/CE \\", r"\midrule"]
groups = (("early", "Early MeanCE checkpoints"), ("late", "Late MeanCE checkpoints"), ("rescue", "Brier checkpoints"))
for kind, title in groups:
    lines.append(r"\multicolumn{7}{@{}l}{\textit{%s}} \\" % title)
    for r in rows:
        if r["kind"] != kind:
            continue
        src = "Brier" if kind == "rescue" else "MeanCE"
        extra = f" ({r['to_takeoff']}k before takeoff)" if kind == "late" else ""
        lines.append(f"seed {r['seed']} @{r['start']}k{extra} & {r['window']} & {cell(r, 'mean_ce')} & {cell(r, 'cat_brier')} & "
                     f"{cell(r, 'cat_huber')} & {100 * r['cat_brier']['rel']:.0f}\\% & {100 * r['cat_huber']['rel']:.0f}\\% \\\\")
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
