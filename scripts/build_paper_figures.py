#!/usr/bin/env python3
"""正文结果图的统一版本（覆盖 build_paper_assets.py 中同名的旧版图）。

风格与 probe_summary / action_ranking / supermimic 一致：版心 1:1、单行面板、(a)(b) 标题、
横向森林图代替倾斜标签、方法名放入共享图例。数据与旧版完全相同，只改呈现方式：
- e0_iqm_poi.pdf           (a) 三个任务组的 IQM  (b) 相邻方法的 PoI
- loss_decomposition_auc.pdf  (a–c) 三个任务的早期 AUC  (d) HL-Gauss 与 C51 相对 MeanCE 的最终回报
- gradient_paths.pdf       (a) Humanoid-Walk 各路由变体  (b) 五个任务上各变体收回的 MeanCE 优势比例
- online_tests.pdf         (a) head/trunk 拆分  (b) SGD 与 Adam  (c) 奖励与 support 联合缩放
hl_gauss_e2.pdf 不再被正文使用（并入 loss_decomposition_auc 的 (d)）。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import build_paper_assets as A
from build_paper_assets import COLORS, MARKERS, NAMES, TEXTWIDTH, ROOT

TITLE = dict(fontsize=8.2, loc="center", pad=4)
MUTE = "#555555"


def boot_ci(vals, n=10000, seed=0):
    v = np.asarray(vals, float)
    m = np.random.default_rng(seed).choice(v, (n, len(v))).mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def hpoint(ax, y, r, color, marker="o", size=4.2):
    A.errorbar(ax, y, r, color, horizontal=True, marker=marker, size=size)


def hstrip(ax, y, vals, color, height=.14):
    vals = np.asarray(vals, float)
    off = np.linspace(-height, height, len(vals)) if len(vals) > 1 else np.zeros(1)
    ax.scatter(vals, y + off - .26, s=10, color=color, alpha=.5, linewidths=0, zorder=2)


def ylabels(ax, labels, top_to_bottom=True):
    n = len(labels)
    ax.set_yticks(range(n))
    ax.set_yticklabels(labels[::-1] if top_to_bottom else labels)
    ax.set_ylim(-.7, n - .4)
    ax.tick_params(axis="y", length=0, right=False)
    ax.grid(axis="y", visible=False)


def method_legend(fig, methods, y=1.07, ncol=None):
    h = [Line2D([], [], ls="", marker=MARKERS[m], color=COLORS[m], mec="white", mew=.4, ms=6) for m in methods]
    fig.legend(h, [NAMES[m] for m in methods], loc="upper center", ncol=ncol or len(methods), frameon=False,
               fontsize=7.6, bbox_to_anchor=(.5, y), handletextpad=.15, columnspacing=1.1)


# ------------------------------------------------------------------ 图：总体表现
def fig_aggregate(e0):
    groups, labels = ("all12", "dmc6", "h1_6"), ("All 12", "DMC 6", "H1 6")
    methods = A.METHODS
    comps = ("huber_over_mse", "mean_ce_over_huber", "c51_over_mean_ce")
    clabs = ("Huber $>$ MSE", "MeanCE $>$ Huber", "C51 $>$ MeanCE")
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.2), gridspec_kw=dict(wspace=.08))
    ax = axes[0]
    off = np.linspace(.27, -.27, len(methods))
    for g, (grp) in enumerate(groups):
        y0 = len(groups) - 1 - g
        for k, m in enumerate(methods):
            hpoint(ax, y0 + off[k], e0["aggregate"][grp]["iqm"][m], COLORS[m], MARKERS[m], size=4.6)
    ylabels(ax, list(labels)); ax.set_xlim(.5, 1.0)
    for y in (.5, 1.5):
        ax.axhline(y, color="#e6e6e6", lw=.6, zorder=0)
    ax.set_xlabel("IQM of return / 1000"); ax.set_title("(a) Final performance", **TITLE)
    ax = axes[1]
    off = np.linspace(.22, -.22, len(comps))
    for g, grp in enumerate(groups):
        y0 = len(groups) - 1 - g
        for k, c in enumerate(comps):
            hpoint(ax, y0 + off[k], e0["aggregate"][grp]["probability_of_improvement"][c], COLORS[methods[k + 1]],
                   MARKERS[methods[k + 1]], size=4.6)
    ax.axvline(.5, color=MUTE, lw=.7, ls=(0, (3, 2)), zorder=1)
    ax.axvspan(0, .5, color="#f3f3f3", zorder=0, lw=0)
    ylabels(ax, ["", "", ""]); ax.set_xlim(.1, 1.0)
    for y in (.5, 1.5):
        ax.axhline(y, color="#e6e6e6", lw=.6, zorder=0)
    for k, lab in enumerate(clabs):
        ax.text(.13, 1 + off[k], lab, fontsize=6.3, color=COLORS[methods[k + 1]], va="center", ha="left")
    ax.set_xlabel("Probability of improvement"); ax.set_title("(b) Adjacent rungs", **TITLE)
    h = [Line2D([], [], ls="", marker=MARKERS[m], color=COLORS[m], mec="white", mew=.4, ms=6) for m in methods]
    fig.legend(h, [NAMES[m] for m in methods], loc="lower center", bbox_to_anchor=(.5, .9), ncol=4, frameon=False,
               fontsize=7.2, handletextpad=.1, columnspacing=1.4)
    fig.subplots_adjust(top=.8)
    A.save(fig, "e0_iqm_poi")


# ------------------------------------------------------------------ 图：损失分解 + 软标签
def fig_loss(e1, reps, e1runs, repruns, e2):
    loss = ("huber", "cat_huber", "cat_brier", "mean_ce")
    fig, axes = plt.subplots(1, 4, figsize=(TEXTWIDTH, 1.9), gridspec_kw=dict(wspace=.72, width_ratios=[1, 1, 1, .95]))
    spec = ((e1, e1runs, "auc_50k_500k", "(a) Humanoid-Walk", "10 seeds, 50k--500k"),
            (reps[0], repruns[0], "auc", "(b) Humanoid-Run", "5 seeds, 100k--500k"),
            (reps[1], repruns[1], "auc", "(c) H1-Slide", "5 seeds, 100k--500k"))
    for ax, (d, rs, key, title, sub) in zip(axes, spec):
        title = title.replace("Humanoid-", "Hum.-")
        for i, m in enumerate(loss):
            vals = [float(r[key]) for r in rs if r["method"] == m]
            r = d["methods"][m]
            c = r.get("auc_mean_ci95", r.get("auc_mean_ci95_seed_bootstrap"))
            A.strip(ax, i, vals, COLORS[m], width=.14)
            A.errorbar(ax, i, {"estimate": r["auc_mean"], "ci95": c}, COLORS[m], marker=MARKERS[m], size=4.8)
        ax.set_xticks([]); ax.set_xlim(-.55, len(loss) - .25)
        ax.set_ylim(bottom=min(0, ax.get_ylim()[0]))
        ax.set_title(title, **TITLE)
        ax.tick_params(axis="x", top=False, bottom=False)
    axes[0].set_ylabel("Early AUC (return)")
    # (d) HL-Gauss 与 C51 相对 MeanCE
    ax = axes[3]
    tasks = list(e2)
    for j, t in enumerate(tasks):
        base = np.mean(e2[t]["methods"]["mean_ce"]["seed_means"])
        for k, m in enumerate(("hl_gauss", "c51")):
            v = 100 * (np.asarray(e2[t]["methods"][m]["seed_means"]) - base) / base
            x0 = j + (k - .5) * .38
            ax.scatter(x0 + np.linspace(-.06, .06, len(v)), v, s=8, color=COLORS[m], alpha=.55, lw=0, zorder=2)
            ax.plot([x0 - .13, x0 + .13], [v.mean()] * 2, color=COLORS[m], lw=1.6, zorder=3, solid_capstyle="butt")
    ax.axhline(0, color=COLORS["mean_ce"], lw=.8, ls=(0, (3, 2)), zorder=1)
    ax.set_xticks(range(len(tasks))); ax.set_xticklabels([A.short(t).replace("Humanoid-Run", "Hum.\nRun").replace("Dog-Run", "Dog\nRun") for t in tasks], fontsize=7.2)
    ax.tick_params(axis="x", top=False, length=0); ax.grid(axis="x", visible=False); ax.set_xlim(-.6, len(tasks) - .4)
    ax.set_ylabel(r"vs.\ MeanCE (\%)", labelpad=2)
    ax.set_title("(d) Final return", **TITLE)
    method_legend(fig, ("huber", "cat_huber", "cat_brier", "mean_ce", "hl_gauss", "c51"), y=1.1)
    A.save(fig, "loss_decomposition_auc")


# ------------------------------------------------------------------ 图：梯度路由
def fig_paths(paths, pruns):
    pm = ("huber", "p1_huber_aux", "p1_ce_aux", "p2_split", "mean_ce")
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, 1.85), gridspec_kw=dict(wspace=.62, width_ratios=[1.05, 1]))
    ax = axes[0]
    for i, m in enumerate(pm):
        y = len(pm) - 1 - i
        vals = [float(r["auc_50k_500k"]) for r in pruns if r["method"] == m]
        r = paths["methods"][m]
        hstrip(ax, y, vals, COLORS[m])
        hpoint(ax, y + .08, {"estimate": r["auc_mean"], "ci95": r["auc_mean_ci95_seed_bootstrap"]}, COLORS[m], MARKERS[m])
        k = r["success_counts"]; k = k.get("200", k.get("gt_200")) if isinstance(k, dict) else None
        if k is not None:
            ax.text(.985, y, f"{k}/10", transform=ax.get_yaxis_transform(), fontsize=7.0, color=COLORS[m], va="center", ha="right")
    ylabels(ax, [NAMES[m] for m in pm]); ax.set_xlim(-10, 330)
    ax.set_xlabel("Early AUC, 50k--500k"); ax.set_title("(a) Humanoid-Walk", **TITLE)
    # (b) 收回的 MeanCE 优势比例：(X − Huber) / (MeanCE − Huber)
    S = json.loads((ROOT / "outputs/trunk_split_summary.json").read_text())["auc"]
    tasks = ("Humanoid-Walk", "Humanoid-Run", "H1-Walk", "H1-Run", "H1-Slide")
    var = (("p1_ce_aux", "ce_trunk"), ("p1_huber_aux", "ctrl"), ("p1_brier_aux", "brier_aux"))
    ax = axes[1]
    off = np.linspace(.2, -.2, len(var))
    for j, t in enumerate(tasks):
        mu = S[t]["mean"]; y0 = len(tasks) - 1 - j
        for k, (m, key) in enumerate(var):
            f = (mu[key] - mu["huber"]) / (mu["mean_ce"] - mu["huber"])
            ax.plot([0, f], [y0 + off[k]] * 2, color=COLORS.get(m, "#999999"), lw=.8, alpha=.5, zorder=2)
            ax.scatter(f, y0 + off[k], s=22, marker=MARKERS.get(m, "o"), color=COLORS.get(m, "#999999"),
                       edgecolors="white", linewidths=.4, zorder=3)
    ax.axvline(0, color=MUTE, lw=.7, zorder=1); ax.axvline(1, color=COLORS["mean_ce"], lw=.7, ls=(0, (3, 2)), zorder=1)
    ylabels(ax, list(tasks)); ax.set_xlim(-.45, 1.75); ax.set_xticks([0, .5, 1]); ax.set_xticklabels(["Huber", "", "MeanCE"])
    ax.set_xlabel("Share of MeanCE's advantage"); ax.set_title("(b) Trunk-only supervision", **TITLE)
    h = [Line2D([], [], ls="", marker=MARKERS.get(m, "o"), color=COLORS.get(m, "#999999"), mec="white", mew=.4, ms=5)
         for m, _ in var]
    ax.legend(h, ["CE-Trunk", "Ctrl", "Brier-aux"], loc="center right", fontsize=7.0, frameon=True,
              handletextpad=.1, borderpad=.25, labelspacing=.2)
    A.save(fig, "gradient_paths")


# ------------------------------------------------------------------ 图：在线检验
def fig_online(appg, refs):
    def auc(stage, variant):
        return [r["auc_50k_500k"] for r in appg.values() if r["job"]["stage"] == stage and r["job"]["variant"] == variant]
    fig, axes = plt.subplots(1, 3, figsize=(TEXTWIDTH, 2.3), gridspec_kw=dict(wspace=.55, width_ratios=[1.15, .95, .9]))
    # (a) head / trunk 拆分（横向）
    ax = axes[0]
    groups = [("mean_ce", refs["mean_ce"], "CE / CE"), ("cat_brier", refs["cat_brier"], "Brier / Brier"),
              ("split_brier_head_ce_trunk", auc("appg-g1b-split", "split_brier_head_ce_trunk"), "Brier / CE"),
              ("split_ce_head_brier_trunk", auc("appg-g1b-split", "split_ce_head_brier_trunk"), "CE / Brier"),
              ("p2_split", refs["p2_split"], "CE / Huber")]
    for i, (m, vals, _) in enumerate(groups):
        y = len(groups) - 1 - i
        hstrip(ax, y, vals, COLORS[m])
        hpoint(ax, y + .08, {"estimate": float(np.mean(vals)), "ci95": boot_ci(vals)}, COLORS[m], MARKERS[m])
    ylabels(ax, [g[2] for g in groups]); ax.set_xlim(-10, 290)
    ax.set_xlabel("Early AUC, 50k--500k"); ax.set_title("(a) Head / trunk loss", **TITLE)
    # (b) SGD 与 Adam
    ax = axes[1]
    ms = ("mean_ce", "cat_brier", "cat_huber")
    for i, m in enumerate(ms):
        for k, (vals, filled) in enumerate(((refs[m], True), (auc("appg-g1a-sgd", m), False))):
            x0 = i + (k - .5) * .38
            ax.scatter(x0 + np.linspace(-.07, .07, len(vals)), vals, s=14, marker=MARKERS[m],
                       facecolors=COLORS[m] if filled else "white", edgecolors=COLORS[m], linewidths=.6, zorder=3)
            ax.plot([x0 - .13, x0 + .13], [np.mean(vals)] * 2, color=COLORS[m], lw=1.5, zorder=2)
    A.style_cat(ax, ["Mean\nCE", "Brier", "Cat-\nHuber"]); ax.tick_params(axis="x", labelsize=7.2)
    ax.set_xlim(-.6, 2.6); ax.set_ylim(-10, 290); ax.set_title("(b) Adam vs.\\ SGD", **TITLE)
    ax.legend([Line2D([], [], ls="", marker="o", mfc="#666666", mec="#666666", ms=4),
               Line2D([], [], ls="", marker="o", mfc="white", mec="#666666", ms=4)], ["Adam", "SGD"],
              loc="upper right", fontsize=7.0, handletextpad=.1, borderpad=.25, labelspacing=.2)
    # (c) 奖励与 support 联合缩放
    ax = axes[2]
    xs = np.array([.1, 1, 10])
    for m in ("mean_ce", "huber", "cat_brier"):
        cols = [auc("appg-g2-scale-c0p1", m), refs[m], auc("appg-g2-scale-c10", m)]
        for x, v in zip(xs, cols):
            ax.scatter(x * np.exp(np.linspace(-.12, .12, len(v))), v, s=6, color=COLORS[m], alpha=.45, lw=0, zorder=2)
        ax.plot(xs, [np.mean(v) for v in cols], color=COLORS[m], lw=1.1, marker=MARKERS[m], ms=4.6, mec="white",
                mew=.4, zorder=3, label=NAMES[m])
    ax.set_xscale("log"); ax.set_xticks(xs); ax.set_xticklabels(["0.1", "1", "10"]); ax.minorticks_off()
    ax.set_xlim(.06, 17); ax.set_ylim(-10, 290); ax.set_xlabel("Scale $c$")
    ax.set_title("(c) Reward scale", **TITLE)
    ax.legend(loc="center right", bbox_to_anchor=(1.02, .42), fontsize=7.0, handletextpad=.2, borderpad=.25, labelspacing=.2, handlelength=1.4)
    A.save(fig, "online_tests")


def main():
    e0 = A.load("outputs/robust_final_eval/summary.json")
    e1 = A.load("outputs/factorial_e1_brier/takeoff_summary.json")
    paths = A.load("outputs/gradient_paths/takeoff_summary.json")
    reps = [A.load(f"outputs/cross_task_replication/{p}/summary.json") for p in ("rep_dmc5", "rep_h15")]
    e2 = A.load("outputs/robust_final_eval/e2_comparison.json")
    e1runs = A.rows("outputs/factorial_e1_brier/takeoff_runs.csv")
    pruns = A.rows("outputs/gradient_paths/takeoff_runs.csv")
    repruns = [A.rows(f"outputs/cross_task_replication/{p}/runs.csv") for p in ("rep_dmc5", "rep_h15")]
    appg = json.loads((ROOT / "outputs/appg_server_results/icl-5090_20261115_075119/appg_results/curves.json").read_text())
    refs = {}
    for f in ("outputs/factorial_e1_brier/takeoff_runs.csv", "outputs/gradient_paths/takeoff_runs.csv"):
        for r in A.rows(f):
            if int(r["seed"]) < 5:
                refs.setdefault(r["method"], {})[int(r["seed"])] = float(r["auc_50k_500k"])
    refs = {m: [v[k] for k in sorted(v)] for m, v in refs.items()}
    fig_aggregate(e0)
    fig_loss(e1, reps, e1runs, repruns, e2)
    fig_paths(paths, pruns)
    fig_online(appg, refs)
    print("paper figures written")


if __name__ == "__main__":
    main()
