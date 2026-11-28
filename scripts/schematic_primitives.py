#!/usr/bin/env python3
"""生成 论文的 teaser（研究问题与核心发现）和 overview（研究设计）示意图。

数值均从已冻结的结果文件读取；样式沿用 build_paper_assets.py。
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import build_paper_assets as A

INK, MUTED, PANEL = "#222222", "#666666", "#f4f4f4"


def canvas(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, w), ylim=(0, h)); ax.axis("off")
    return fig, ax


def rbox(ax, x, y, w, h, ec, fc="white", lw=.9, r=.06, alpha_fill=None, z=1):
    if alpha_fill is not None:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                    fc=ec, ec="none", alpha=alpha_fill, zorder=z))
        fc = "none"
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, zorder=z + .1))


def arrow(ax, x0, y0, x1, y1, color="#444444", lw=.9, ms=7):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=ms,
                                shrinkA=0, shrinkB=0), zorder=3)


def t(ax, x, y, s, size=7.5, color=INK, ha="center", va="center", **kw):
    ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, **kw)


def glyph_scalar(ax, cx, cy, color, w=.42):
    ax.plot([cx - w / 2, cx + w / 2], [cy, cy], color=MUTED, lw=.6)
    ax.plot([cx + .05], [cy], marker="o", ms=4.2, color=color, mec="white", mew=.5, zorder=4)


def glyph_hist(ax, cx, cy, color, w=.42, h=.26, seed=3):
    xs = np.linspace(-1, 1, 9)
    p = np.exp(-((xs - .15) ** 2) / .18) + .35 * np.exp(-((xs + .6) ** 2) / .05)
    p = p / p.max() * h
    bw = w / len(xs)
    for i, v in enumerate(p):
        ax.add_patch(Rectangle((cx - w / 2 + i * bw, cy - h / 2), bw * .82, v, fc=color, ec="none", alpha=.85, zorder=4))
    ax.plot([cx - w / 2, cx + w / 2], [cy - h / 2, cy - h / 2], color=MUTED, lw=.6)


def teaser(e0, norm):
    W, H = A.TEXTWIDTH, 2.2
    fig, ax = canvas(W, H)
    # (a) 一个分布式 critic 同时改变三件事
    t(ax, 1.6, H - .1, r"\textbf{(a)} One comparison, three changes", 7.8)
    for x, name, sub, col, glyph, read in (
            (.02, "Huber", "scalar critic", A.COLORS["huber"], glyph_scalar, r"$\widehat Q\in\mathbb{R}$"),
            (2.46, "C51", "distributional", A.COLORS["c51"], glyph_hist, r"$\widehat Q=\vv^{\!\top}\! p$")):
        rbox(ax, x, .5, .74, 1.38, col, alpha_fill=.1)
        rbox(ax, x, .5, .74, 1.38, col)
        t(ax, x + .37, 1.69, r"\textbf{%s}" % name, 8.2, col)
        t(ax, x + .37, 1.52, sub, 5.6, MUTED)
        glyph(ax, x + .37, 1.12, col, w=.46)
        t(ax, x + .37, .72, read, 6.8, INK)
    rows = [("representation", r"scalar $\to$ probabilities on atoms"),
            ("loss", r"Huber $\to$ cross-entropy"),
            ("Bellman backup", r"scalar $y$ $\to$ next-state distribution")]
    for k, (head, body) in enumerate(rows):
        y = 1.64 - k * .44
        t(ax, 1.61, y + .06, r"\textcircled{\scriptsize %d}\ \textbf{%s}" % (k + 1, head), 7.0)
        t(ax, 1.61, y - .1, body, 6.0, MUTED)
        arrow(ax, .82, y - .22, 2.4, y - .22, color="#a0a0a0", lw=.7, ms=6)
    t(ax, 1.6, .22, r"\textit{The actor uses only $\mathbb{E}[Z]$. Which change helps?}", 7.0)

    # (b) 核心发现
    t(ax, 4.33, H - .1, r"\textbf{(b)} Where the gain appears", 7.8)
    sub = fig.add_axes([3.78 / W, .5 / H, 1.36 / W, 1.38 / H])
    ms = ("huber", "mean_ce", "c51")
    for i, m in enumerate(ms):
        A.errorbar(sub, i, e0["aggregate"]["all12"]["iqm"][m], A.COLORS[m], marker=A.MARKERS[m], size=5)
    sub.set_xticks(range(3)); sub.set_xticklabels(["Huber", "MeanCE", "C51"], fontsize=7)
    sub.tick_params(axis="x", length=0, top=False, pad=3)
    sub.set_xlim(-.5, 2.5); sub.set_ylim(.66, 1.02); sub.set_yticks([.7, .8, .9, 1.0])
    sub.set_ylabel("IQM (return/1000)", fontsize=6.8, labelpad=2); sub.tick_params(axis="y", labelsize=6.3)
    sub.grid(axis="x", visible=False)
    d = norm["scales"]["divide_1000"]["all12"]["iqm_differences"]
    for i, key in enumerate(("mean_ce_minus_huber", "c51_minus_mean_ce")):
        r = d[key]; sig = r["ci95"][0] > 0 or r["ci95"][1] < 0
        col = A.COLORS[ms[i + 1]] if sig else MUTED
        sub.plot([i + .12, i + .12, i + .88, i + .88], [.946, .956, .956, .946], color=col, lw=.6)
        sub.text(i + .5, .985, (r"$\mathbf{%+.3f}$" if sig else r"$%+.3f$") % r["estimate"], fontsize=6.6,
                 color=col, ha="center", va="center")
    t(ax, 4.33, .22, r"MeanCE: CE on \emph{scalar} targets", 6.6, MUTED)
    A.save(fig, "teaser")


def overview():
    W, H = A.TEXTWIDTH, 2.55
    fig, ax = canvas(W, H)
    pw, gap, top, bot = 1.59, .17, H - .02, .02
    xs = [.02 + i * (pw + gap) for i in range(3)]
    heads = [r"Q1\enspace Where is the gain?", r"Q2\enspace Which component?", r"Q3\enspace How does CE help?"]
    foots = [(r"\S4.2, \S4.6--4.7", r"12 tasks; SAC and model-based"),
             (r"\S4.3--4.4", r"3 tasks, 5--10 seeds, early AUC"),
             (r"\S3.4, \S5", r"theory, interventions, probes")]
    for x, h, (sec, f) in zip(xs, heads, foots):
        rbox(ax, x, bot, pw, top - bot, "#c4c4c4", fc=PANEL, lw=.6, r=.07, z=0)
        t(ax, x + pw / 2, top - .15, r"\textbf{%s}" % h, 7.4)
        ax.plot([x + .08, x + pw - .08], [top - .29, top - .29], color="#cccccc", lw=.5)
        t(ax, x + pw / 2, .27, r"\textbf{%s}" % sec, 6.0, MUTED)
        t(ax, x + pw / 2, .13, f, 5.8, MUTED)
    for i in range(2):
        arrow(ax, xs[i] + pw + .025, 1.3, xs[i + 1] - .025, 1.3, color="#555555", lw=1.0, ms=8)

    def chain(x0, items, y0, step, bw=.64):
        for k, (m, note) in enumerate(items):
            y = y0 - k * step
            rbox(ax, x0, y - .1, bw, .2, A.COLORS[m], alpha_fill=.12, r=.04)
            rbox(ax, x0, y - .1, bw, .2, A.COLORS[m], r=.04)
            t(ax, x0 + bw / 2, y, r"\textbf{%s}" % A.NAMES[m], 6.3, A.COLORS[m])
            if k:
                arrow(ax, x0 + bw / 2, y + step - .1, x0 + bw / 2, y + .1, color="#777777", lw=.7, ms=5)
                t(ax, x0 + bw + .06, y + step / 2, note, 5.9, MUTED, ha="left", linespacing=1.15)

    chain(xs[0] + .1, [("mse", ""), ("huber", "robust loss"), ("mean_ce", "categorical\nencoding + CE"),
                       ("c51", "distributional\nbackup")], 2.1, .48)
    chain(xs[1] + .1, [("huber", ""), ("cat_huber", "+ categorical\nhead"), ("cat_brier", "+ two-hot target,\nsame optimum"),
                       ("mean_ce", "+ CE loss")], 2.1, .38)
    x = xs[1]
    rbox(ax, x + .1, .42, pw - .2, .34, A.COLORS["hl_gauss"], alpha_fill=.1, r=.04)
    rbox(ax, x + .1, .42, pw - .2, .34, A.COLORS["hl_gauss"], lw=.6, r=.04)
    t(ax, x + pw / 2, .59, r"\textbf{HL-Gauss} vs \textbf{C51}" + "\n" +
      r"fixed vs adaptive soft target", 5.9, INK, linespacing=1.2)
    x = xs[2]
    items = [(r"Error-signal theory", "CE: $g=p-m$\nBrier: $g=2F(p)(p-m)$"),
             (r"Gradient routing", "CE-Trunk, -Ctrl, CE-Head:\nwhere does CE act?"),
             (r"Probes and ranking", "fixed-data correction;\nMonte Carlo action ranking")]
    for k, (h, body) in enumerate(items):
        y = 1.95 - k * .55
        rbox(ax, x + .08, y - .25, pw - .16, .48, "#a8a8a8", fc="white", lw=.5, r=.04)
        t(ax, x + .15, y + .12, r"\textbf{%s}" % h, 6.5, ha="left")
        t(ax, x + .15, y - .08, body, 5.8, MUTED, ha="left", linespacing=1.2)
    A.save(fig, "overview")


def main():
    plt.rcParams["text.latex.preamble"] = (r"\usepackage{amsmath,amssymb,xcolor}"
                                           r"\newcommand{\vv}{\mathbf{v}}")
    e0 = A.load("outputs/robust_final_eval/summary.json")
    norm = A.load("outputs/robust_final_eval/normalization_sensitivity.json")
    teaser(e0, norm)
    overview()
    import build_schematics  # 科学示意图风格的版本，覆盖上面的旧版 teaser / overview
    build_schematics.main()
    print("schematics generated")


if __name__ == "__main__":
    main()
