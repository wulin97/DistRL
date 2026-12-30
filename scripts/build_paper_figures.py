#!/usr/bin/env python3
"""正文结果图的统一版本（覆盖 build_paper_assets.py 中同名的旧版图）。

风格与 probe_summary / action_ranking / supermimic 一致：版心 1:1、单行面板、(a)(b) 标题、
横向森林图代替倾斜标签、方法名放入共享图例。数据与旧版完全相同，只改呈现方式：
- e0_iqm_poi.pdf           (a) 三个任务组的 IQM  (b) 相邻方法的 PoI
- loss_decomposition_auc.pdf  (a–c) 从头训练，三个任务的学习曲线  (d–h) 从同一检查点出发的训练曲线，每个起点一张
- loss_correction.pdf      两个 atom 的示意：推力、误差信号、曲率（CE 与 Brier）
- routing_results.pdf      第 5.2 节：辅助输出层与两部分分别用不同 loss（gradient_paths.pdf 是旧版，不再使用）
- online_tests.pdf         (a) SGD 与 Adam  (b) 奖励与 support 联合缩放（附录 A）
hl_gauss_e2.pdf 不再使用；HL-Gauss 的数字在附录正文与 tab:hl 中。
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
    methods = ("mse", "huber", "cat_huber", "mean_ce", "c51")
    e0 = {"aggregate": A.load("outputs/robust_final_eval/ladder_summary.json")}   # 由 summarize_ladder.py 生成，含 Cat-Huber
    comps = ("cat_huber_over_huber", "mean_ce_over_cat_huber", "c51_over_mean_ce")
    ph, top, bot = 1.12, .3, .34                    # 与图 7 相同的顶部图例、底部标签和字号
    H = ph + top + bot
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, H), gridspec_kw=dict(
        left=.085, right=.99, top=1 - top / H, bottom=bot / H, wspace=.06))
    ax = axes[0]
    off = np.linspace(.27, -.27, len(methods))
    for g, (grp) in enumerate(groups):
        y0 = len(groups) - 1 - g
        for k, m in enumerate(methods):
            hpoint(ax, y0 + off[k], e0["aggregate"][grp]["iqm"][m], COLORS[m], MARKERS[m], size=4.2)
    ylabels(ax, list(labels)); ax.set_xlim(.5, 1.0)
    for y in (.5, 1.5):
        ax.axhline(y, color="#e6e6e6", lw=.6, zorder=0)
    ax.set_xlabel("IQM of return / 1000"); ax.set_title("(a) Final performance", **TITLE)
    ax = axes[1]
    off = np.linspace(.22, -.22, len(comps))
    for g, grp in enumerate(groups):
        y0 = len(groups) - 1 - g
        for k, c in enumerate(comps):
            hpoint(ax, y0 + off[k], e0["aggregate"][grp]["probability_of_improvement"][c], COLORS[methods[k + 2]],
                   MARKERS[methods[k + 2]], size=4.2)
    ax.axvline(.5, color=MUTE, lw=.7, ls=(0, (3, 2)), zorder=1)
    ax.axvspan(0, .5, color="#f3f3f3", zorder=0, lw=0)
    ylabels(ax, ["", "", ""]); ax.set_xlim(-.05, 1.03)
    for y in (.5, 1.5):
        ax.axhline(y, color="#e6e6e6", lw=.6, zorder=0)
    ax.set_xlabel("Probability of improvement"); ax.set_title("(b) Each critic vs.\\ the one before it", **TITLE)
    h = [Line2D([], [], ls="", marker=MARKERS[m], color=COLORS[m], mec="white", mew=.4, ms=6) for m in methods]
    fig.legend(h, [NAMES[m] for m in methods], loc="upper center", bbox_to_anchor=(.53, 1.02), ncol=5, frameon=False,
               fontsize=7.6, handletextpad=.1, columnspacing=1.4)
    for ax in axes:
        ax.tick_params(labelsize=6.6, pad=2); ax.xaxis.label.set_size(7); ax.xaxis.labelpad = 1.5
    axes[0].tick_params(axis="y", labelsize=7)
    A.save(fig, "e0_iqm_poi")


# ------------------------------------------------------------------ 图：爬梯子（第 1、2 步的学习速度）
def fig_ladder_speed(e1, reps, e1runs, repruns):
    ms = ("huber", "cat_huber", "mean_ce")
    fig, axes = plt.subplots(1, 3, figsize=(TEXTWIDTH * .92, 1.75), gridspec_kw=dict(wspace=.3))
    spec = ((e1, e1runs, "auc_50k_500k", "(a) Humanoid-Walk"), (reps[0], repruns[0], "auc", "(b) Humanoid-Run"),
            (reps[1], repruns[1], "auc", "(c) H1-Slide"))
    for ax, (d, rs, key, title) in zip(axes, spec):
        for i, m in enumerate(ms):
            r = d["methods"][m]
            A.strip(ax, i, [float(q[key]) for q in rs if q["method"] == m], COLORS[m], width=.14)
            A.errorbar(ax, i, {"estimate": r["auc_mean"], "ci95": r.get("auc_mean_ci95", r.get("auc_mean_ci95_seed_bootstrap"))},
                       COLORS[m], marker=MARKERS[m], size=5)
        ax.set_xlim(-.55, 2.55); ax.set_ylim(bottom=min(0, ax.get_ylim()[0]))
        ax.set_xticks([.5, 1.5]); ax.set_xticklabels(["Step 1", "Step 2"], fontsize=5.8)
        ax.tick_params(axis="x", length=0, top=False); ax.grid(axis="x", visible=False)
        ax.set_title(title, **TITLE)
    axes[0].set_ylabel("AUC (return)")
    method_legend(fig, ms, y=1.12)
    A.save(fig, "ladder_speed")


# ------------------------------------------------------------------ 图：损失分解 + 软标签
def band(ax, x, ys, m):
    """均值线与 ±1 标准差阴影（跨 run），与 GitHub README 的学习曲线同一画法。"""
    ys = np.asarray(ys, float) / 1000
    mu, sd = ys.mean(0), ys.std(0, ddof=1)
    ax.fill_between(x, mu - sd, mu + sd, color=COLORS[m], alpha=.15, lw=0, zorder=2)
    ax.plot(x, mu, color=COLORS[m], lw=1.4, zorder=3)


def fig_loss():
    from matplotlib.ticker import MaxNLocator, StrMethodFormatter
    P = ROOT / "outputs/theory_probe"
    ph, top, gap, bot = .74, .4, .56, .34          # 坐标框高度、顶部图例、行距、底部标签（英寸）
    H = top + 2 * ph + gap + bot
    fig, grid = plt.subplots(2, 4, figsize=(TEXTWIDTH, H), gridspec_kw=dict(
        left=.085, right=.99, top=1 - top / H, bottom=bot / H, wspace=.3, hspace=gap / ph))
    # (a–c) 从头训练
    scratch = json.loads((P / "scratch_curves.json").read_text())
    for ax, (task, title, n) in zip(grid[0, :3], (("humanoid-walk", "(a) Humanoid-Walk", 10), ("humanoid-run", "(b) Humanoid-Run", 5), ("h1-slide", "(c) H1-Slide", 5))):
        steps = sorted(set.intersection(*(set(map(int, r["curve"])) for r in scratch if r["task"] == task)))
        for m in ("huber", "cat_brier", "mean_ce"):
            cs = [r["curve"] for r in scratch if r["task"] == task and r["method"] == m]
            assert len(cs) == n, (task, m, len(cs))
            band(ax, np.array(steps) / 1e6, [[c[str(s)] for s in steps] for c in cs], m)
        ax.set_title(title, **TITLE); ax.set_xlim(.1, .5)   # (b)(c) 首次共同评估在 100k，三图统一从此处画起
        ax.set_xlabel("Steps (M)", fontsize=7, labelpad=1.5)
    # (d–h) 从同一检查点出发；竖虚线为检查点
    d150, d400 = (list(json.loads((P / f).read_text()).values()) for f in ("branch_adam_curves_all.json", "branch_adamlong_curves.json"))
    d250 = list(json.loads((P / "branch_rescue250_curves.json").read_text()).values())   # Brier 检查点的 250k 分支（30 个 run）
    src = json.loads((P / "branch_source_curves.json").read_text())
    S3 = (4, 6, 8)
    forks = (("(d) MeanCE, 50k", d400, "branch-adamlong-early", "mean_ce", [[(s, 50) for s in S3]], 400),
             ("(e) MeanCE, 100k", d400, "branch-adamlong-early", "mean_ce", [[(s, 100) for s in S3]], 400),
             ("(f) MeanCE, 150k", d400, "branch-adamlong-early", "mean_ce", [[(s, 150) for s in S3]], 400),
             ("(g) MeanCE, 250k", d150, "branch-adam-stall", "mean_ce", [[(4, 250)]], 150),
             ("(h) Brier, 250k", d250, "branch-adamlong-rescue", "cat_brier", [[(7, 250)]], 250))
    # 每个起点一对线。横轴为总训练步数；ckpt 之前为共同训练（灰线）。(g) 三个后期 ckpt（200k/250k/300k）中取居中的 250k，与 (h) 同步数；(h) 只画 seed 7：另外两个 Brier ckpt（seed 0、1）在两种 loss 下都没有 run 起飞，正文写明
    for ax, (title, data, prefix, origin, groups, horizon) in zip(grid.flat[3:], forks):
        for ckpts in groups:
            k = ckpts[0][1]; assert all(c[1] == k for c in ckpts)
            pre = [{int(q) // 1000: v for q, v in src[f"{origin}_s{s}"]["curve"].items() if int(q) <= k * 1000} for s, _ in ckpts]
            xp = sorted(pre[0])
            ax.plot(np.array(xp) / 1000, [np.mean([c[q] for c in pre]) / 1000 for q in xp], color="#8a8a8a", lw=1.4, zorder=2)
            for m in ("cat_brier", "mean_ce"):
                ys = []
                for (s, _), c in zip(ckpts, pre):
                    runs = [v["curve"] for v in data if v["stage"] == f"{prefix}-hw-s{s}-{k}k" and v["variant"] == m]
                    assert len(runs) == 5, (prefix, s, k, m, len(runs))
                    steps = sorted(int(q) for q in runs[0] if int(q) <= horizon * 1000)
                    ys += [[c[k]] + [r[str(q)] for q in steps] for r in runs]
                x = (k + np.array([0] + steps) / 1000) / 1000
                if len(groups) == 1:
                    band(ax, x, ys, m)
                else:
                    ax.plot(x, np.mean(ys, 0) / 1000, color=COLORS[m], lw=1.2, zorder=3)
            ax.axvline(k / 1000, color="#222222", lw=.8, ls=(0, (3, 2)), zorder=1)
        ax.set_title(title, **TITLE); ax.set_xlim(0, .56); ax.set_ylim(-.08, .62)
        ax.set_xlabel("Steps (M)", fontsize=7, labelpad=1.5)
    for ax in grid.flat:
        ax.xaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 5, 10])); ax.yaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 5, 10]))
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}")); ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.tick_params(labelsize=6.6, pad=2)
    for ax in grid[:, 0]:
        ax.set_ylabel("Return / 1000", fontsize=7, labelpad=2)
    ms = ("huber", "cat_brier", "mean_ce")
    fig.legend([Line2D([], [], color=COLORS[m], lw=1.6) for m in ms] + [Line2D([], [], color="#8a8a8a", lw=1.6), Line2D([], [], color="#222222", lw=.8, ls=(0, (3, 2)))],
               [NAMES[m] for m in ms] + ["Before checkpoint", "Checkpoint"], loc="upper center", ncol=5,
               frameon=False, fontsize=7.6, bbox_to_anchor=(.53, 1.02), handlelength=1.8, columnspacing=1.4)
    A.save(fig, "loss_decomposition_auc")


# ------------------------------------------------------------------ 图：两个 loss 的纠错差异（示意，精确公式）
def fig_correction():
    """两个 atom：预测 (0.99, 0.01)，目标 (0, 1)。(a) 与图 2(b) 同一画法，箭头从 atom 2 的预测概率出发，长度为推力的精确值。"""
    ce, br = COLORS["mean_ce"], COLORS["cat_brier"]
    ph, top, bot = .9, .34, .34                     # 与图 4、7 相同的顶部图例、底部标签和字号
    H = ph + top + bot
    fig, axes = plt.subplots(1, 3, figsize=(TEXTWIDTH, H), gridspec_kw=dict(
        left=.05, right=.985, top=1 - top / H, bottom=bot / H, wspace=.3, width_ratios=[1.75, 1, 1]))
    ax = axes[0]; e = .01
    for x0, c, name, g, lab in ((0, br, "Brier", 4 * e * (1 - e) ** 2, "0.039"), (2.5, ce, "CE", 1 - e, "0.99")):
        ax.bar([x0, x0 + 1], [1 - e, e], width=.5, color="#c4c8cc", zorder=2)
        ax.bar([x0 + 1], [1], width=.5, fill=False, ec="#111111", lw=.7, ls=(0, (2, 1.5)), zorder=2)
        hl = min(.16, .7 * g)
        ax.arrow(x0 + 1, e, 0, g, width=.06, head_width=.24 if g > .5 else .14, head_length=hl, length_includes_head=True, fc=c, ec="none", zorder=5)
        ax.text(x0 + 1.32, .5 if g > .5 else .1, lab, color=c, fontsize=7, ha="left", va="center")
        ax.text(x0 + .5, 1.13, r"\textbf{%s}" % name, color=c, fontsize=7.4, ha="center", va="center")
    ax.text(3.82, .3, r"($25\times$)", color=ce, fontsize=7, ha="left", va="center")
    ax.axvline(2.08, color="#bbbbbb", lw=.7, zorder=1)
    ax.set_xlim(-.4, 4.72); ax.set_ylim(0, 1.26); ax.set_xticks([0, 1, 2.5, 3.5]); ax.set_xticklabels(["atom 1", "atom 2"] * 2)
    ax.set_yticks([0, 1]); ax.grid(False); ax.tick_params(axis="x", length=0, top=False); ax.set_title("(a) Push on an unlikely target", **TITLE)
    f1, g1 = (lambda x: 1 - x), (lambda x: 4 * x * (1 - x) ** 2)
    f2, g2 = (lambda x: x * (1 - x)), (lambda x: 4 * x ** 2 * (1 - x) ** 2)
    for ax, f, g, title, hi in ((axes[1], f1, g1, "(b) Error signal", 1), (axes[2], f2, g2, "(c) Curvature", .1)):
        x = np.linspace(0, hi, 400)
        ax.plot(x, f(x), color=ce, lw=1.5); ax.plot(x, g(x), color=br, lw=1.5)
        ax.set_xlim(0, hi); ax.set_xticks([0, hi / 2, hi]); ax.set_xticklabels(["0", f"{hi / 2:g}", f"{hi:g}"])
        ax.set_xlabel("Probability of atom 2", fontsize=7, labelpad=1.5); ax.set_title(title, **TITLE)
    axes[1].set_ylim(0, 1.05); axes[1].set_yticks([0, .5, 1]); axes[1].set_yticklabels(["0", "0.5", "1"])
    axes[2].set_ylim(0, .1); axes[2].set_yticks([0, .05, .1]); axes[2].set_yticklabels(["0", "0.05", "0.1"])
    for ax in axes: ax.tick_params(labelsize=6.6, pad=2)
    axes[0].tick_params(axis="x", labelsize=7)
    h = [Line2D([], [], color=br, lw=1.6), Line2D([], [], color=ce, lw=1.6), plt.Rectangle((0, 0), 1, 1, fc="#c4c8cc", ec="none"),
         plt.Rectangle((0, 0), 1, 1, fc="none", ec="#111111", lw=.7, ls=(0, (2, 1.5)))]
    fig.legend(h, ["Brier", "CE", "Prediction $p$", "Target $m$"], loc="upper center", bbox_to_anchor=(.52, 1.04), ncol=4, frameon=False,
               fontsize=7.6, handlelength=1.5, handleheight=.8, handletextpad=.5, columnspacing=1.6)
    A.save(fig, "loss_correction")


# ------------------------------------------------------------------ 图：梯度路由
def fig_routing(paths, pruns):
    """第 5.2 节结果：(a) Humanoid-Walk 上的辅助输出层；(b) 五个任务上收回的 MeanCE 优势比例；(c) 两部分分别用不同 loss。"""
    from routing_data import NEW, split_auc
    ph, top, bot = 1.35, .2, .5
    H = ph + top + bot
    fig = plt.figure(figsize=(TEXTWIDTH, H))
    w = lambda x, dx: fig.add_axes([x, bot / H, dx, ph / H])
    axes = [w(.112, .185), w(.412, .163), w(.638, .357)]
    col = lambda m: "#5F611A" if m == "p1_brier_aux" else COLORS[m]
    mk = lambda m: "s" if m == "p1_brier_aux" else ("D" if m == "p1_huber_aux" else "o")
    # (a)
    ax = axes[0]; pm = ("huber", "p1_huber_aux", "p1_brier_aux", "p1_ce_aux", "mean_ce")
    ab = [r for r in NEW.values() if r["job"]["stage"] == "appg-x-auxbrier-humanoid-walk"]
    for i, m in enumerate(pm):
        y = len(pm) - 1 - i
        if m == "p1_brier_aux":
            vals = [r["auc_50k_500k"] for r in ab]; k = sum(bool(r["takeoff_200"]) for r in ab)
        else:
            vals = [float(r["auc_50k_500k"]) for r in pruns if r["method"] == m]
            k = paths["methods"][m]["success_counts"]; k = k.get("200", k.get("gt_200"))
        assert len(vals) == 10
        ax.barh(y, np.mean(vals), height=.62, color=col(m), alpha=.35, lw=0, zorder=2)
        ax.scatter(vals, y + np.linspace(-.2, .2, 10), s=6, color=col(m), lw=0, zorder=3)
        ax.text(.985, y, f"{k}/10", transform=ax.get_yaxis_transform(), fontsize=6.8, color=col(m), va="center", ha="right", zorder=5)
        print("aux", m, round(float(np.mean(vals)), 1), k)
    ylabels(ax, ["Huber", "Huber+Huber", "Huber+Brier", "Huber+CE", "MeanCE"]); ax.set_xlim(0, 415); ax.set_xticks([0, 100, 200, 300])
    ax.set_xlabel("AUC", labelpad=1); ax.set_title("(a) Auxiliary output layer", fontsize=7.5, pad=3)
    # (b)
    ax = axes[1]; auc = json.loads((ROOT / "outputs/trunk_split_summary.json").read_text())["auc"]
    tasks = ("Humanoid-Walk", "Humanoid-Run", "H1-Walk", "H1-Run", "H1-Slide")
    for j, tk in enumerate(tasks):
        mu = auc[tk]["mean"]; y = len(tasks) - 1 - j
        sh = {m: 100 * (mu[k] - mu["huber"]) / (mu["mean_ce"] - mu["huber"]) for m, k in
              (("p1_ce_aux", "ce_trunk"), ("p1_huber_aux", "ctrl"), ("p1_brier_aux", "brier_aux"))}
        ax.barh(y, sh["p1_ce_aux"], height=.62, color=col("p1_ce_aux"), alpha=.35, lw=0, zorder=2)
        for m, v in sh.items():
            ax.scatter(v, y, s=16, marker=mk(m), color=col(m), edgecolors="white", linewidths=.4, zorder=4)
        ax.text(max(sh.values()) + 6, y, rf"{sh['p1_ce_aux']:.0f}\%", fontsize=6.2, color=col("p1_ce_aux"), va="center", zorder=5)
        print("share", tk, {m: round(v, 1) for m, v in sh.items()})
    ax.axvline(0, color=MUTE, lw=.7, zorder=1); ax.axvline(100, color=COLORS["mean_ce"], lw=.8, ls=(0, (3, 2)), zorder=1)
    ylabels(ax, [k.replace("Humanoid-", "Humanoid-\n") for k in tasks]); ax.set_xlim(-16, 116); ax.set_xticks([0, 100]); ax.set_xticklabels(["Huber", "MeanCE"])
    ax.set_xlabel("Share of advantage", labelpad=1); ax.set_title("(b) Advantage recovered", fontsize=7.5, pad=3)
    ax.legend([Line2D([], [], ls="", marker=mk(m), color=col(m), mec="white", mew=.4, ms=4.4) for m in ("p1_ce_aux", "p1_huber_aux", "p1_brier_aux")],
              ["+CE", "+Huber", "+Brier"], loc="upper center", bbox_to_anchor=(.5, -.23), ncol=3, frameon=False, fontsize=6.4,
              handletextpad=0, columnspacing=.6, borderaxespad=0)
    # (c)
    ax = axes[2]; D = split_auc()
    cr = (("both", "mean_ce", "Both-CE (MeanCE)"), ("shared", "split_brier_head_ce_trunk", "Shared-CE"),
          ("output", "split_ce_head_brier_trunk", "Output-CE"), ("brier", "cat_brier", "Both-Brier (Brier)"), ("huber", "p2_split", "Shared-Huber"))
    x0, ticks = 0, []
    for tk, d in D.items():
        n = len(d); ticks.append(x0 + (n - 1) / 2)
        for i, (key, m, _) in enumerate(c for c in cr if c[0] in d):
            v = d[key]; ax.bar(x0 + i, np.mean(v), width=.8, color=COLORS[m], alpha=.4, lw=0, zorder=2)
            ax.scatter(x0 + i + np.linspace(-.22, .22, 5), v, s=5, color=COLORS[m], lw=0, zorder=3)
            ax.text(x0 + i, max(v) + 6, f"{np.mean(v):.0f}", fontsize=6.6, color=COLORS[m], ha="center", va="bottom", zorder=5)
        x0 += n + .8
    ax.set_xticks(ticks); ax.set_xticklabels([k.replace("-", "-\n") for k in D]); ax.set_xlim(-.7, x0 - 1.1); ax.set_ylim(0, 365)
    ax.set_yticks([0, 100, 200, 300]); ax.set_ylabel("AUC", labelpad=1); ax.set_title("(c) Separate losses", fontsize=7.5, pad=3)
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=COLORS[m], alpha=.6, lw=0) for _, m, _ in cr], [c[2] for c in cr], loc="upper right",
              fontsize=6.4, frameon=False, handlelength=.8, handleheight=.7, handletextpad=.35, labelspacing=.15, borderaxespad=.15)
    for ax in axes:
        ax.tick_params(length=2, labelsize=7); ax.grid(axis="y" if ax is axes[2] else "x", color="#e4e4e4", lw=.5); ax.set_axisbelow(True)
        ax.xaxis.label.set_size(7.2); ax.yaxis.label.set_size(7.2)
    for ax in axes[:2]: ax.tick_params(axis="y", length=0)
    axes[2].tick_params(axis="x", length=0)
    A.save(fig, "routing_results")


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
    ax.set_xlabel("Share of MeanCE's advantage"); ax.set_title("(b) Share recovered by the auxiliary layer", **TITLE)
    h = [Line2D([], [], ls="", marker=MARKERS.get(m, "o"), color=COLORS.get(m, "#999999"), mec="white", mew=.4, ms=5)
         for m, _ in var]
    ax.legend(h, ["Huber+CE", "Huber+Huber", "Huber+Brier"], loc="center right", fontsize=7.0, frameon=True,
              handletextpad=.1, borderpad=.25, labelspacing=.2)
    A.save(fig, "gradient_paths")


# ------------------------------------------------------------------ 图：在线检验
def fig_online(appg, refs):
    def auc(stage, variant):
        return [r["auc_50k_500k"] for r in appg.values() if r["job"]["stage"] == stage and r["job"]["variant"] == variant]
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH * .72, 1.75), gridspec_kw=dict(wspace=.3))
    # (a) SGD 与 Adam
    ax = axes[0]
    ms = ("mean_ce", "cat_brier", "cat_huber")
    for i, m in enumerate(ms):
        for k, (vals, filled) in enumerate(((refs[m], True), (auc("appg-g1a-sgd", m), False))):
            x0 = i + (k - .5) * .38
            ax.scatter(x0 + np.linspace(-.07, .07, len(vals)), vals, s=14, marker=MARKERS[m],
                       facecolors=COLORS[m] if filled else "white", edgecolors=COLORS[m], linewidths=.6, zorder=3)
            ax.plot([x0 - .13, x0 + .13], [np.mean(vals)] * 2, color=COLORS[m], lw=1.5, zorder=2)
    A.style_cat(ax, ["Mean\nCE", "Brier", "Cat-\nHuber"]); ax.tick_params(axis="x", labelsize=7.2)
    ax.set_xlim(-.6, 2.6); ax.set_ylim(-10, 290); ax.set_ylabel("AUC", labelpad=1); ax.set_title("(a) Adam vs.\\ SGD", **TITLE)
    ax.legend([Line2D([], [], ls="", marker="o", mfc="#666666", mec="#666666", ms=4),
               Line2D([], [], ls="", marker="o", mfc="white", mec="#666666", ms=4)], ["Adam", "SGD"],
              loc="upper right", fontsize=7.0, handletextpad=.1, borderpad=.25, labelspacing=.2)
    # (b) 奖励与 support 联合缩放
    ax = axes[1]
    xs = np.array([.1, 1, 10])
    for m in ("mean_ce", "huber", "cat_brier"):
        cols = [auc("appg-g2-scale-c0p1", m), refs[m], auc("appg-g2-scale-c10", m)]
        for x, v in zip(xs, cols):
            ax.scatter(x * np.exp(np.linspace(-.12, .12, len(v))), v, s=6, color=COLORS[m], alpha=.45, lw=0, zorder=2)
        ax.plot(xs, [np.mean(v) for v in cols], color=COLORS[m], lw=1.1, marker=MARKERS[m], ms=4.6, mec="white",
                mew=.4, zorder=3, label=NAMES[m])
    ax.set_xscale("log"); ax.set_xticks(xs); ax.set_xticklabels(["0.1", "1", "10"]); ax.minorticks_off()
    ax.set_xlim(.06, 17); ax.set_ylim(-10, 290); ax.set_xlabel("Scale $c$")
    ax.set_title("(b) Reward scale", **TITLE)
    ax.legend(loc="center right", bbox_to_anchor=(1.02, .4), fontsize=6.2, handletextpad=.2, borderpad=.25, labelspacing=.2, handlelength=1.4)
    A.save(fig, "online_tests")


def fig_refit():
    """固定数据重拟合（第 5.1 节）：Brier 与 CE 的 held-out 误差比。
    (a) 400 步，各损失用各自最优步长；(b) Adam 3e-4 时误差占初始误差的比例（中位数与四分位带）；(c) 同一学习率、100 步，训练全部层 / 只训共享层 / 只训输出层。"""
    rb = ROOT / "outputs/fixed_data_probe/rule_based"
    grids = {"sgd": (0.01, 0.03, 0.1, 0.3, 1., 3., 10., 30.), "adam": (1e-4, 3e-4, 1e-3, 3e-3, 1e-2)}
    marks = {"humanoid-walk": ("o", "Humanoid-Walk"), "humanoid-run": ("s", "Humanoid-Run"), "h1hand-slide": ("^", "H1-Slide")}

    def err(runs, opt, lr, m, u, sub="all"):
        x = [row["all"]["q_mae"] for r in runs if r["optimizer"] == opt and abs(r["lr"] - lr) < 1e-12
             and r["subset"] == sub and r["method"] == m for row in r["rows"] if row["update"] == u]
        x = [v for v in x if v is not None and np.isfinite(v)]
        return float(np.mean(x)) if len(x) == 2 else np.inf

    steps = (0, 25, 50, 100, 200, 400)
    cases, traj = [], {"mean_ce": [], "cat_brier": []}
    for f in sorted((rb / "ablation").glob("*.json")):
        d = json.loads(f.read_text()); ext = rb / "lr_extension" / f.name
        runs = d["runs"] + (json.loads(ext.read_text())["runs"] if ext.exists() else [])
        if err(d["runs"], "adam", 3e-4, "mean_ce", 0) < .5:
            continue
        tuned = [min(err(runs, o, lr, "cat_brier", 400) for lr in g) / min(err(runs, o, lr, "mean_ce", 400) for lr in g)
                 for o, g in grids.items()]
        same = [err(d["runs"], "adam", 3e-4, "cat_brier", 100, k) / err(d["runs"], "adam", 3e-4, "mean_ce", 100, k)
                for k in ("all", "trunk", "head")]
        for m in traj:
            y = [err(d["runs"], "adam", 3e-4, m, u) for u in steps]
            traj[m].append(np.array(y) / y[0])
        cases.append((marks[d["env"].split("/")[-1].replace("-v0", "")][0], tuned, same))
    assert len(cases) == 26
    ph, top, bot = .95, .42, .32
    H = ph + top + bot
    fig = plt.figure(figsize=(TEXTWIDTH, H))
    w = lambda x, dx: fig.add_axes([x, bot / H, dx, ph / H])
    axes = [w(.085, .21), w(.38, .21), w(.65, .345)]
    rng = np.random.default_rng(0)
    for ax, k, labs, title in ((axes[0], 1, ["SGD", "Adam"], "(a) Tuned learning rates"),
                               (axes[2], 2, ["all\nlayers", "shared\nlayers", "output\nlayer"], "(c) Agents' rate, 100 updates")):
        for i in range(len(labs)):
            v = [c[k][i] for c in cases]
            for c, y in zip(cases, v):
                ax.scatter(i - .16 + rng.uniform(-.13, .13), y, s=13, marker=c[0], facecolors="white",
                           edgecolors=COLORS["cat_brier"], linewidths=.8, zorder=3)
            g = float(np.exp(np.mean(np.log(v))))
            ax.plot([i - .36, i + .04], [g] * 2, color="#222222", lw=1.6, zorder=4)
            ax.text(i + .08, g, (f"{g:.2f}" if abs(g - 1) < .05 else f"{g:.1f}") + r"$\times$", fontsize=6.8, va="center", ha="left",
                    color="#222222", zorder=6, bbox=dict(fc="white", ec="none", pad=.6))
            print(title, labs[i], round(float(np.exp(np.mean(np.log(v)))), 2), sum(y > 1 for y in v))
        ax.axhline(1, color="#555555", lw=.8, ls=(0, (3, 2)), zorder=1)
        ax.grid(axis="y", color="#e4e4e4", lw=.5); ax.set_axisbelow(True)
        ax.set_yscale("log"); ax.set_ylim(.24, 13); ax.set_yticks([.5, 1, 2, 5, 10]); ax.set_yticklabels(["0.5", "1", "2", "5", "10"])
        ax.yaxis.set_minor_locator(plt.NullLocator()); ax.tick_params(length=2)
        ax.set_xlim(-.45, len(labs) - (.22 if len(labs) == 2 else .36)); ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs)
        ax.set_title(title, fontsize=7.5, pad=3)
    axes[0].set_ylabel("Error, Brier / CE", labelpad=1)
    ax = axes[1]
    for m, n in (("cat_brier", "Brier"), ("mean_ce", "CE")):
        y = np.array(traj[m]); q = np.percentile(y, [25, 50, 75], axis=0)
        ax.fill_between(steps, q[0], q[2], color=COLORS[m], alpha=.15, lw=0, zorder=2)
        ax.plot(steps, q[1], color=COLORS[m], lw=1.4, marker="o", ms=2.4, zorder=3, label=n)
        print(m, np.round(q[1], 3))
        k = steps.index(100); up = m == "cat_brier"
        ax.annotate(rf"{100 * q[1][k]:.0f}\%", (100, q[1][k]), xytext=(4, 3) if up else (-4, -3), textcoords="offset points",
                    fontsize=6.8, color=COLORS[m], ha="left" if up else "right", va="bottom" if up else "top", zorder=6)
    ax.grid(color="#e4e4e4", lw=.5); ax.set_axisbelow(True); ax.tick_params(length=2)
    ax.set(xlim=(0, 400), ylim=(0, 1.1)); ax.set_xticks([0, 100, 200, 300, 400]); ax.set_yticks([0, .5, 1])
    ax.set_xlabel("Updates", labelpad=1); ax.set_ylabel("Remaining error", labelpad=1)
    ax.set_title("(b) Agents' rate, Adam", fontsize=7.5, pad=3)
    ax.legend(frameon=False, fontsize=6.8, loc="upper right", handlelength=1.3, borderaxespad=.2, labelspacing=.2)
    fig.legend([Line2D([], [], ls="", marker=m, mfc="white", mec=COLORS["cat_brier"], ms=4) for m, _ in marks.values()],
               [n for _, n in marks.values()], loc="upper center", ncol=3, frameon=False, fontsize=7, handletextpad=.1, borderaxespad=.1)
    A.save(fig, "refit_results")


def fig_ranking():
    """第 5.3 节结果：(a) 各自策略的状态上 1M 的 Kendall tau；(b) H1-Slide 500k，Brier 与 MeanCE；(c) 同一批状态与动作，1M。"""
    AR = ROOT / "outputs/action_ranking"
    load = lambda sub: [json.loads(f.read_text()) for f in sorted((AR / sub).glob("*.json"))]
    own, shared, b500 = load("pilot"), load("shared"), load("brier_500k")
    ph, top, bot = 1.3, .38, .36
    H = ph + top + bot
    fig = plt.figure(figsize=(TEXTWIDTH, H))
    w = lambda x, dx: fig.add_axes([x, bot / H, dx, ph / H])
    axes = [w(.075, .4), w(.545, .145), w(.785, .212)]

    def marks(ax, x, v, m, dx, digits=2, lift=0.):
        ax.scatter(x + np.linspace(-.16, .16, len(v)) * dx, v, s=11, facecolors="white", edgecolors=COLORS[m], linewidths=.8, zorder=3)
        mu = float(np.mean(v)); ax.plot([x - dx * .38, x + dx * .38], [mu] * 2, color=COLORS[m], lw=1.8, zorder=4)
        s = f"{mu:.{digits}f}".replace("-", r"$-$"); ax.text(x, max(v) + .018 + lift, s, fontsize=6.4, color=COLORS[m], va="bottom", ha="center", zorder=5)
    ax = axes[0]; ms = ("huber", "cat_huber", "mean_ce", "c51")
    LIFT = {(0, "huber"): .035, (1, "cat_huber"): .035, (2, "huber"): .042, (2, "mean_ce"): .035}   # 错开相邻数字
    for i, (env, _) in enumerate((("h1hand-walk-v0", 0), ("h1hand-run-v0", 0), ("h1hand-slide-v0", 0))):
        for k, m in enumerate(ms):
            v = [d["summary"]["tau"] for d in own if d["env"] == env and d["method"] == m and d["step"] == 1_000_000]
            assert len(v) == 3, (env, m); marks(ax, i * 4.7 + k * 1.08, v, m, 1., lift=LIFT.get((i, m), 0.)); print(env, m, round(float(np.mean(v)), 3))
    ax.set_xticks([1.6 + 4.7 * i for i in range(3)]); ax.set_xticklabels(["H1-Walk", "H1-Run", "H1-Slide"]); ax.set_xlim(-.75, 13.7)
    ax.set_ylim(-.13, .39); ax.set_yticks([-.1, 0, .1, .2, .3]); ax.set_ylabel(r"Kendall's $\tau$", labelpad=1)
    ax.set_title("(a) Own states, 1M steps", fontsize=7.5, pad=3)
    ax.text(13.55, -.03, "random", fontsize=6, color=MUTE, ha="right", va="top")
    ax = axes[1]
    for k, m in enumerate(("cat_brier", "mean_ce")):
        v = [d["summary"]["tau"] for d in b500 if d["env"] == "h1hand-slide-v0" and d["method"] == m]
        assert len(v) == 5; marks(ax, k, v, m, .8, lift=.018 if m == "cat_brier" else 0.); print("500k", m, np.round(v, 3))
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Brier", "MeanCE"]); ax.set_xlim(-.6, 1.6); ax.set_ylim(-.25, .19); ax.set_yticks([-.2, -.1, 0, .1])
    ax.set_title("(b) H1-Slide, 500k", fontsize=7.5, pad=3)
    for ax in axes[:2]:
        ax.axhline(0, color=MUTE, lw=.8, ls=(0, (3, 2)), zorder=1); ax.grid(axis="y", color="#e4e4e4", lw=.5); ax.grid(axis="x", visible=False)
        ax.set_axisbelow(True); ax.tick_params(length=2, labelsize=7); ax.tick_params(axis="x", length=0); ax.yaxis.label.set_size(7.2)
    axes[1].tick_params(axis="x", labelsize=6.2)
    ax = axes[2]; mm = ("huber", "mean_ce", "c51")
    M = np.array([[np.mean([r["tau"] for d in shared if d["method"] == a for r in d["states"] if r["source"] == b and r["tau"] == r["tau"]]) for b in mm] for a in mm])
    ax.imshow(M, cmap="RdBu_r", vmin=-.18, vmax=.18, aspect="auto"); print(np.round(M, 3))
    for i in range(3):
        for j in range(3):
            s = f"{abs(M[i, j]):.2f}"; s = (r"$-$" if M[i, j] < 0 and s != "0.00" else "") + s
            ax.text(j, i, s, ha="center", va="center", fontsize=6.8, color="white" if abs(M[i, j]) > .1 else "#222222")
    ax.set_xticks(range(3)); ax.set_xticklabels([NAMES[m] for m in mm]); ax.set_yticks(range(3)); ax.set_yticklabels([NAMES[m] for m in mm])
    ax.tick_params(top=False, right=False, length=0, labelsize=6, pad=2); ax.grid(False); ax.set_xlabel("states of", fontsize=7, labelpad=1);
    ax.set_title("(c) Same states", fontsize=7.5, pad=3)
    fig.legend([Line2D([], [], color=COLORS[m], lw=1.8) for m in ms], [NAMES[m] for m in ms], loc="upper left", bbox_to_anchor=(.085, 1.01), ncol=4,
               frameon=False, fontsize=7, handlelength=1.2, columnspacing=1.2, handletextpad=.4, borderaxespad=.1)
    A.save(fig, "ranking_results")


# ------------------------------------------------------------------ 图：SuperMimic（与 Fig. 7 同一画法）
def fig_supermimic():
    """(a)(b) 两个 imagination horizon 的训练回报；(c) 逐 seed 配对差值。线与阴影为 5 个 seed 的均值 ±1 SD。"""
    import csv
    C = {}
    with open(ROOT / "outputs/supermimic_5seed/summaries/training_and_clean/learning_curves_by_seed.csv") as f:
        for r in csv.DictReader(f):
            C.setdefault((int(r["horizon"]), r["variant"], int(r["seed"])), []).append((int(r["iteration"]), float(r["smoothed_online_return"])))
    ph, top, bot = .86, .4, .34
    H = ph + top + bot
    fig, axes = plt.subplots(1, 3, figsize=(TEXTWIDTH, H), gridspec_kw=dict(left=.075, right=.99, top=1 - top / H, bottom=bot / H, wspace=.27))
    ink = {16: COLORS["mean_ce"], 32: "#333333"}
    for ax, h, title in zip(axes, (16, 32), ("(a) Horizon $H=16$", "(b) Horizon $H=32$")):
        x = np.array([i for i, _ in sorted(C[(h, "mse", 0)])]) / 1000
        ys = {}
        for v, m in (("mse", "mse"), ("meance", "mean_ce")):
            ys[v] = np.array([[y for _, y in sorted(C[(h, v, s)])] for s in range(5)])
            band(ax, x, ys[v] * 1000, m)                      # band 按 Return/1000 画，这里的回报不需要缩放
        ax.set_title(title, **TITLE); ax.set_ylim(0, 46); ax.set_yticks([0, 10, 20, 30, 40])
        d = ys["meance"] - ys["mse"]; mu, sd = d.mean(0), d.std(0, ddof=1)
        axes[2].fill_between(x, mu - sd, mu + sd, color=ink[h], alpha=.15, lw=0, zorder=2)
        axes[2].plot(x, mu, color=ink[h], lw=1.4, zorder=3)
    ax = axes[2]; ax.axhline(0, color="#222222", lw=.8, ls=(0, (3, 2)), zorder=1)
    ax.set_ylim(-4, 4.6); ax.set_yticks([-4, -2, 0, 2, 4]); ax.set_title("(c) MeanCE $-$ MSE", **TITLE)
    ax.text(98, 3.1, "$H=16$: $+1.93$", color=ink[16], fontsize=6.8, ha="right", va="bottom")
    ax.text(98, -.9, "$H=32$: $+0.20$", color=ink[32], fontsize=6.8, ha="right", va="top")
    for ax in axes:
        ax.set_xlim(0, 100); ax.set_xticks([0, 25, 50, 75, 100]); ax.tick_params(labelsize=6.6, pad=2)
        ax.set_xlabel("Iterations (k)", fontsize=7, labelpad=1.5)
    axes[0].set_ylabel("Training return", fontsize=7, labelpad=2)
    fig.legend([Line2D([], [], color=COLORS[m], lw=1.6) for m in ("mse", "mean_ce")], [NAMES[m] for m in ("mse", "mean_ce")], loc="upper center",
               ncol=2, frameon=False, fontsize=7.6, bbox_to_anchor=(.53, 1.02), handlelength=1.8, columnspacing=1.4)
    A.save(fig, "supermimic")


def main():
    e0 = A.load("outputs/robust_final_eval/summary.json")
    e1 = A.load("outputs/factorial_e1_brier/takeoff_summary.json")
    paths = A.load("outputs/gradient_paths/takeoff_summary.json")
    reps = [A.load(f"outputs/cross_task_replication/{p}/summary.json") for p in ("rep_dmc5", "rep_h15")]
    e2 = A.load("outputs/robust_final_eval/e2_comparison.json")
    e1runs = A.rows("outputs/factorial_e1_brier/takeoff_runs.csv")
    pruns = A.rows("outputs/gradient_paths/takeoff_runs.csv")
    repruns = [A.rows(f"outputs/cross_task_replication/{p}/runs.csv") for p in ("rep_dmc5", "rep_h15")]
    appg = json.loads((ROOT / "outputs/online_tests/results/curves.json").read_text())
    refs = {}
    for f in ("outputs/factorial_e1_brier/takeoff_runs.csv", "outputs/gradient_paths/takeoff_runs.csv"):
        for r in A.rows(f):
            if int(r["seed"]) < 5:
                refs.setdefault(r["method"], {})[int(r["seed"])] = float(r["auc_50k_500k"])
    refs = {m: [v[k] for k in sorted(v)] for m, v in refs.items()}
    fig_aggregate(e0)
    fig_ladder_speed(e1, reps, e1runs, repruns)
    fig_loss()
    fig_refit()
    fig_correction()
    fig_routing(paths, pruns)
    fig_ranking()
    fig_supermimic()
    fig_online(appg, refs)
    print("paper figures written")


if __name__ == "__main__":
    main()
