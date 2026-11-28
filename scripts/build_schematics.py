#!/usr/bin/env python3
"""科学示意图风格的 teaser（图 1）、overview（图 2）与梯度路由示意图（图 7）。

风格：白底、细黑边直角框、浅色填充（淡蓝/淡橙/淡灰）、黑色前向箭头、红色虚线梯度箭头、
衬线字体与公式记号、灰色斜体栏目标题、虚线分隔。数值从冻结结果读取。
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import build_paper_assets as A

INK, MUTED, SEP = "#111111", "#474747", "#9a9a9a"
BLUE, ORANGE, GRAYF, REDF = "#dde8f4", "#fbe6c8", "#efefef", "#f8e1dc"
GRAD = "#b2341b"
CAT, DIST = A.COLORS["mean_ce"], A.COLORS["c51"]     # 类别化一步得到 MeanCE，分布式一步得到 C51


def canvas(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, w), ylim=(0, h)); ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text="", fc="white", ec="#2b2b2b", lw=.8, size=7, ls="-", color=INK, z=2, **kw):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.025", fc=fc, ec=ec,
                                lw=lw, ls=ls, zorder=z))
    if text:
        ax.text(x + w / 2, y + h / 2, text, fontsize=size, color=color, ha="center", va="center",
                zorder=z + 1, linespacing=1.15, **kw)


def arr(ax, x0, y0, x1, y1, color=INK, lw=.9, ls="-", rad=0., ms=6.5):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=4,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls, mutation_scale=ms,
                                shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}"))


def t(ax, x, y, s, size=7, color=INK, ha="center", va="center", **kw):
    ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, **kw)


def vsep(ax, x, y0, y1):
    ax.plot([x, x], [y0, y1], color=SEP, lw=.6, ls=(0, (4, 3)))


def hbrace(ax, x0, x1, y, h=.05, color=INK, lw=.6):
    ax.plot([x0, x0, x1, x1], [y - h, y, y, y - h], color=color, lw=lw)


# ------------------------------------------------------------------ 图 1
def teaser(e0, norm):
    """(a) 标量 critic 与 C51 的两条流水线，三项变化标在发生的位置；(b) 结果。"""
    from schematic_primitives import glyph_scalar, glyph_hist
    W, H = A.TEXTWIDTH, 2.1
    fig, ax = canvas(W, H)
    t(ax, 1.78, H - .1, r"\textbf{(a) One comparison, three changes}", 7.6)
    cx = {"head": 1.52, "out": 2.22, "loss": 2.86, "tgt": 3.36}
    heads = [("head", 1, "representation", CAT), ("loss", 2, "loss", CAT), ("tgt", 3, "target", DIST)]
    for key, k, lab, c in heads:
        ax.add_patch(plt.Circle((cx[key], 1.88), .062, fc="white", ec=c, lw=.8, zorder=3))
        t(ax, cx[key], 1.88, r"\textbf{%d}" % k, 6.2, c, zorder=4)
        t(ax, cx[key], 1.72, r"\textbf{%s}" % lab, 6.6, c)
        ax.plot([cx[key], cx[key]], [.36, 1.6], color=c, lw=.5, ls=(0, (2, 2)), alpha=.7, zorder=0)
    rows = [(1.27, "huber", "Huber", "scalar\nhead", glyph_scalar, r"$\widehat Q$", "Huber", r"$y$", None),
            (.62, "c51", "C51", "categ.\nhead", glyph_hist, r"$p$", "CE", r"$m$", glyph_hist)]
    for y, key, name, head, glyph, out, loss, tgt, tg in rows:
        t(ax, .04, y, r"\textbf{%s}" % name, 7.4, A.COLORS[key], ha="left")
        t(ax, .6, y, r"$s,a$", 6.8)
        box(ax, .76, y - .15, .42, .3, "trunk", fc=BLUE, size=6.4)
        arr(ax, .68, y, .76, y, ms=5)
        box(ax, cx["head"] - .25, y - .17, .5, .34, head, fc=ORANGE, size=6.2)
        arr(ax, 1.18, y, cx["head"] - .25, y, ms=5)
        arr(ax, cx["head"] + .25, y, cx["out"] - .28, y, ms=5)
        glyph(ax, cx["out"], y + .02, A.COLORS[key], w=.42) if key == "huber" else glyph(ax, cx["out"], y + .03, A.COLORS[key], w=.42, h=.24)
        t(ax, cx["out"], y - .21, out, 6.6)
        box(ax, cx["loss"] - .22, y - .13, .44, .26, loss, fc="white", ec=GRAD, ls=(0, (3, 2)), size=6.5)
        arr(ax, cx["out"] + .27, y, cx["loss"] - .22, y, ms=5)
        if tg:
            tg(ax, cx["tgt"], y + .03, DIST, w=.34, h=.2)
            t(ax, cx["tgt"], y - .2, tgt, 6.6)
        else:
            t(ax, cx["tgt"], y, tgt, 7.0)
        arr(ax, cx["tgt"] - .18, y, cx["loss"] + .22, y, ms=5)
    t(ax, 1.8, .16, r"\textit{Same trunk; the actor reads only $\mathbb{E}[Z]$. MeanCE makes changes 1 and 2 only.}",
      6.2, MUTED)
    vsep(ax, 3.62, .05, H - .05)
    t(ax, 4.42, H - .1, r"\textbf{(b) Where the gain appears}", 7.6)
    sub = fig.add_axes([3.98 / W, .36 / H, 1.12 / W, 1.48 / H])
    ms = ("huber", "mean_ce", "c51")
    for i, m in enumerate(ms):
        A.errorbar(sub, i, e0["aggregate"]["all12"]["iqm"][m], A.COLORS[m], marker=A.MARKERS[m], size=4.8)
    sub.set_xticks(range(3)); sub.set_xticklabels(["Huber", "MeanCE", "C51"], fontsize=6.2)
    sub.tick_params(axis="x", length=0, top=False, pad=2); sub.tick_params(axis="y", labelsize=6.2)
    sub.set_xlim(-.5, 2.5); sub.set_ylim(.66, 1.04); sub.set_yticks([.7, .8, .9, 1.0])
    sub.set_ylabel("IQM, return/1000", fontsize=6.4, labelpad=1.5); sub.grid(axis="x", visible=False)
    d = norm["scales"]["divide_1000"]["all12"]["iqm_differences"]
    for i, (key, c) in enumerate((("mean_ce_minus_huber", CAT), ("c51_minus_mean_ce", DIST))):
        r = d[key]; sig = r["ci95"][0] > 0 or r["ci95"][1] < 0
        sub.plot([i + .12, i + .12, i + .88, i + .88], [.946, .956, .956, .946], color=c, lw=.8)
        sub.text(i + .5, .99, (r"$\mathbf{%+.3f}$" if sig else r"$%+.3f$") % r["estimate"], fontsize=5.9,
                 color=c, ha="center", va="center")
    A.save(fig, "teaser")


# ------------------------------------------------------------------ 图 2
def _tint(c, a):
    import matplotlib.colors as mc
    r = np.array(mc.to_rgb(c)); return tuple(1 - a * (1 - r))


def overview():
    """逐层放大的路线图：左侧问题栏；Q1 阶梯；淡色梯形把某一步放大成下一层的框（Q2、HL-Gauss、Q3）。
    视觉语言与图 1 一致：方法名着色加粗、trunk 淡蓝、损失红色虚线框、梯度路径红色。"""
    from matplotlib.patches import Polygon
    W, H = A.TEXTWIDTH, 2.4
    fig, ax = canvas(W, H)
    L, R = .76, W - .03            # 内容区左右边界
    bh = .25

    def node(x, y, w, m=None, lab=None, fc="white", ec="#2b2b2b", ls="-", size=6.8, color=INK):
        if m:
            box(ax, x - w / 2, y - bh / 2, w, bh, r"\textbf{%s}" % A.NAMES[m], color=A.COLORS[m],
                fc=_tint(A.COLORS[m], .13), size=size, lw=.85)
        else:
            box(ax, x - w / 2, y - bh / 2, w, bh, lab, fc=fc, ec=ec, ls=ls, size=size, color=color, lw=.85)

    def chain(X, y, w, labs, cols=None, above=True, lss=None, acols=None):
        for k in range(len(X) - 1):
            ac = acols[k] if acols else INK
            arr(ax, X[k] + w / 2, y, X[k + 1] - w / 2, y, color=ac, lw=.95, ms=6.5,
                ls=lss[k] if lss else "-")
            if labs[k]:
                c = cols[k] if cols else INK
                t(ax, (X[k] + X[k + 1]) / 2, y + (.215 if above else -.2), labs[k], 6.3, c)

    def frame(x0, x1, y0, y1, c):
        box(ax, x0, y0, x1 - x0, y1 - y0, fc=_tint(c, .05), ec=_tint(c, .55), lw=.7, z=0)

    def zoom(a0, a1, y_top, x0, x1, y_bot, c):
        ax.add_patch(Polygon([(a0, y_top), (a1, y_top), (x1, y_bot), (x0, y_bot)], closed=True,
                             fc=_tint(c, .07), ec="none", zorder=-1))
        for (xa, xb) in ((a0, x0), (a1, x1)):
            ax.plot([xa, xb], [y_top, y_bot], color=_tint(c, .55), lw=.7, ls=(0, (3, 2)), zorder=-1)

    def gutter(top, q, line1, line2, sec):
        t(ax, .02, top - .09, r"\textbf{%s}" % q, 8.4, ha="left")
        t(ax, .02, top - .27, r"\textbf{%s}" % line1, 6.4, ha="left")
        t(ax, .02, top - .39, r"\textbf{%s}" % line2, 6.4, ha="left")
        t(ax, .02, top - .52, sec, 5.9, MUTED, ha="left")

    # Q1：阶梯
    y1 = 2.04; w1 = .7
    X1 = list(np.linspace(L + .4, R - .4, 4))
    for x, m in zip(X1, ("mse", "huber", "mean_ce", "c51")):
        node(x, y1, w1, m)
    chain(X1, y1, w1, ["robust loss", r"\textbf{categorical step}", r"\textbf{distributional step}"],
          [INK, CAT, DIST])
    gutter(H - .03, "Q1", "Where is", "the gain?", r"\S4.2, \S4.6--4.7")

    # Q2：放大类别化一步；右侧放大分布式一步
    f2 = (.93, 1.43); y2 = 1.1; split = R - 1.12
    frame(L, split - .05, *f2, CAT); frame(split + .05, R, *f2, DIST)
    zoom(X1[1] + w1 / 2, X1[2] - w1 / 2, y1 - .03, L, split - .05, f2[1], CAT)
    zoom(X1[2] + w1 / 2, X1[3] - w1 / 2, y1 - .03, split + .05, R, f2[1], DIST)
    w2 = .6
    X2 = list(np.linspace(L + .4, split - .45, 4))
    for x, m in zip(X2, ("huber", "cat_huber", "cat_brier", "mean_ce")):
        node(x, y2, w2, m, size=6.1)
    chain(X2, y2, w2, ["+ head", "+ target", r"\textbf{+ CE loss}"], [INK, INK, CAT])
    xr = (split + .05 + R) / 2
    box(ax, split + .09, y2 - bh / 2, R - split - .13, bh, fc="white", lw=.85)
    parts = [(r"\textbf{HL-Gauss}", A.COLORS["hl_gauss"]), ("vs.", INK), (r"\textbf{C51}", A.COLORS["c51"])]
    rend = fig.canvas.get_renderer(); objs = []
    for s, c in parts:
        objs.append(ax.text(0, y2, s, fontsize=5.9, color=c, ha="left", va="center"))
    ws = [o.get_window_extent(rend).width / fig.dpi for o in objs]
    gap = .035; x = xr + .005 - (sum(ws) + 2 * gap) / 2
    for o, w in zip(objs, ws):
        o.set_x(x); x += w + gap
    t(ax, xr, y2 + .215, r"fixed vs.\ adaptive target", 6.0, INK)
    gutter(f2[1], "Q2", "Which", "component?", r"\S4.3--4.4")

    # Q3：放大 CE 损失的作用路径
    f3 = (.04, .54); y3 = .215
    frame(L, R, *f3, CAT)
    zoom(X2[2] + w2 / 2, X2[3] - w2 / 2, y2 - .03, L, R, f3[1], CAT)
    w3 = .76
    X3 = list(np.linspace(L + .44, R - .44, 5))
    node(X3[0], y3, w3, lab=r"\textbf{CE loss}", ec=GRAD, ls=(0, (3, 2)), color=GRAD, size=6.3)
    node(X3[1], y3, w3, lab=r"signal $p-m$", color=GRAD, size=6.3)
    node(X3[2], y3, w3, lab="shared trunk", fc=BLUE, size=6.3)
    node(X3[3], y3, w3, lab="action ranking", fc=ORANGE, size=6.3)
    node(X3[4], y3, w3, lab="control", fc=GRAYF, size=6.3)
    chain(X3, y3, w3, [r"\textit{derivation}", r"\textit{refits, routing}", r"\textit{MC probe}",
                       r"\textit{association}"], [MUTED] * 4,
          lss=["-", "-", "-", (0, (3, 2))], acols=[GRAD, GRAD, INK, INK])
    gutter(f3[1], "Q3", "How does", "CE help?", r"\S3.4, \S5")
    ax.plot([.7, .7], [.06, H - .04], color=SEP, lw=.6, ls=(0, (4, 3)))
    A.save(fig, "overview")


# ------------------------------------------------------------------ 图 7
def routing():
    W, H = A.TEXTWIDTH, 1.85
    fig, ax = canvas(W, H)
    # (a) 辅助头：loss 框与 (b) 的 loss A / loss B 同高，两图高度一致
    t(ax, 1.45, H - .1, r"\textbf{(a) Auxiliary head on a scalar critic}", 7.6)
    t(ax, .06, .95, r"$s,a$", 7.0)
    box(ax, .3, .76, .55, .38, r"trunk" + "\n" + r"$h_\omega$", fc=BLUE, size=6.8)
    box(ax, 1.06, 1.03, .86, .27, r"scalar head", fc=ORANGE, size=6.6)
    box(ax, 1.06, .6, .86, .27, r"aux.\ cat.\ head", fc=ORANGE, size=6.6)
    arr(ax, .16, .95, .3, .95)
    arr(ax, .85, 1.02, 1.06, 1.165); arr(ax, .85, .88, 1.06, .735)
    arr(ax, 1.92, 1.165, 2.07, 1.165)
    t(ax, 2.1, 1.165, r"$\widehat Q$: actor, target", 6.4, ha="left")
    t(ax, 1.97, .735, r"\textit{not used for control}", 6.0, MUTED, ha="left")
    box(ax, 1.1, 1.4, .78, .22, r"$\mathrm{Huber}(\widehat Q-y)$", fc="white", ec=GRAD, ls=(0, (3, 2)), size=6.2)
    box(ax, .7, .22, 1.7, .22, r"CE / Exp-Huber / Brier on $\phi(y)$", fc="white", ec=GRAD, ls=(0, (3, 2)),
        size=6.2)
    arr(ax, 1.49, 1.4, 1.49, 1.3, color=GRAD, ls=(0, (3, 2)))
    arr(ax, 1.1, 1.51, .575, 1.14, color=GRAD, ls=(0, (3, 2)), rad=.3)   # 落在 trunk 上沿中点
    arr(ax, 1.49, .44, 1.49, .6, color=GRAD, ls=(0, (3, 2)))
    arr(ax, .7, .33, .575, .76, color=GRAD, ls=(0, (3, 2)), rad=-.3)   # 落在 trunk 下沿中点
    vsep(ax, 2.92, .05, H - .05)
    # (b) 拆分 critic
    x0 = 3.02
    t(ax, (2.92 + W) / 2, H - .1, r"\textbf{(b) Split losses on one critic}", 7.6)
    t(ax, x0 + .06, .95, r"$s,a$", 7.0)
    box(ax, x0 + .3, .76, .5, .38, "trunk\n" + r"$h_\omega$", fc=BLUE, size=6.8)
    box(ax, x0 + 1.02, .76, .5, .38, "head\n" + r"$\psi$", fc=ORANGE, size=6.8)
    arr(ax, x0 + .16, .95, x0 + .3, .95); arr(ax, x0 + .8, .95, x0 + 1.02, .95); arr(ax, x0 + 1.52, .95, x0 + 1.72, .95)
    t(ax, x0 + 1.74, .95, r"$\widehat Q=\mathbf{v}^{\!\top}p$", 6.6, ha="left")
    box(ax, x0 + .72, 1.4, 1.1, .22, r"loss A on $\ell_\psi(\mathrm{sg}(h_\omega))$", fc="white", ec=GRAD,
        ls=(0, (3, 2)), size=6.1)
    box(ax, x0 - .02, .22, 1.1, .22, r"loss B on $\ell_{\mathrm{sg}(\psi)}(h_\omega)$", fc="white", ec=GRAD,
        ls=(0, (3, 2)), size=6.1)
    arr(ax, x0 + 1.27, 1.4, x0 + 1.27, 1.14, color=GRAD, ls=(0, (3, 2)))
    arr(ax, x0 + .55, .44, x0 + .55, .76, color=GRAD, ls=(0, (3, 2)))
    # 图例
    ax.plot([x0 + 1.32, x0 + 1.52], [.38, .38], color=INK, lw=.75)
    t(ax, x0 + 1.56, .38, "forward pass", 6.0, MUTED, ha="left")
    ax.plot([x0 + 1.32, x0 + 1.52], [.2, .2], color=GRAD, lw=.75, ls=(0, (3, 2)))
    t(ax, x0 + 1.56, .2, "loss gradient", 6.0, MUTED, ha="left")
    A.save(fig, "gradient_routing_schematic")


# ------------------------------------------------------------------ 补充材料示意图
def frame_label(ax, x, y, s, size=6.2):
    t(ax, x, y, r"\textit{%s}" % s, size, MUTED)


def probe_protocol():
    """固定数据探针：冻结数据与目标，复制旧 critic，用三种损失重拟合，读出 held-out 指标。全部连线正交。"""
    W, H = A.TEXTWIDTH, 1.95
    fig, ax = canvas(W, H)
    DASH = (0, (3, 2))
    yt, yb = 1.32, .58                    # 上下两行的中心线
    frame_label(ax, .98, H - .1, "frozen")
    box(ax, .04, yt - .2, .86, .4, "old checkpoint\n" + r"actor $\pi_{\mathrm{old}}$", fc=GRAYF, size=6.3)
    box(ax, .04, yb - .2, .86, .4, "new checkpoint\ntarget actor, critics", fc=GRAYF, size=6.3)
    box(ax, 1.12, yt - .2, .82, .4, "rollouts\n" + r"train $|$ held-out", size=6.3)
    box(ax, 1.12, yb - .2, .82, .4, "shifted targets\n" + r"$y'$ on each $(s,a)$", size=6.3)
    arr(ax, .9, yt, 1.12, yt); arr(ax, .9, yb, 1.12, yb)
    arr(ax, 1.53, yt - .2, 1.53, yb + .2, ms=5)
    vsep(ax, 2.08, .1, H - .05)
    frame_label(ax, 3.07, H - .1, "refit a copy of the old critic, 400 updates")
    box(ax, 2.18, .22, 1.8, 1.48, fc="white", ec=SEP, lw=.6, ls=DASH, z=0)
    t(ax, 3.08, 1.6, r"init.: Cat-Huber or MeanCE critic", 6.0, MUTED)
    box(ax, 2.3, yt - .19, .55, .38, "trunk\n" + r"$h_\omega$", fc=BLUE, size=6.5)
    box(ax, 3.05, yt - .19, .55, .38, "head\n" + r"$\psi$", fc=ORANGE, size=6.5)
    arr(ax, 1.94, yt, 2.3, yt); arr(ax, 2.85, yt, 3.05, yt)
    t(ax, 3.79, yt, r"$p,\,\widehat Q$", 6.6)
    arr(ax, 3.6, yt, 3.66, yt, ms=4)
    box(ax, 2.42, yb - .13, 1.32, .26, r"Huber / Brier / CE vs.\ $y'$", fc="white", ec=GRAD, ls=DASH, size=6.2)
    arr(ax, 1.94, yb, 2.42, yb)
    for x in (2.575, 3.325):
        arr(ax, x, yb + .13, x, yt - .19, color=GRAD, ls=DASH)
    t(ax, 2.95, (yb + yt) / 2 - .02, r"\textit{all/head/trunk}", 5.6, GRAD)
    t(ax, 3.08, .1, r"Adam or SGD, fresh optimizer", 5.9, MUTED)
    vsep(ax, 4.08, .1, H - .05)
    frame_label(ax, 4.62, H - .1, "held-out readouts")
    box(ax, 4.2, yt - .2, .9, .4, "Q error\n" + r"$|\widehat Q-y'|$", size=6.4)
    box(ax, 4.2, yb - .2, .9, .4, "target overlap\n" + r"$p^{\top}m$", size=6.4)
    arr(ax, 3.93, yt, 4.2, yt)
    ax.plot([4.12, 4.12], [yt, yb], color=INK, lw=.9, zorder=4)
    arr(ax, 4.12, yb, 4.2, yb, ms=5)
    A.save(fig, "probe_protocol")


def ranking_protocol():
    """动作排序：(a) 对每个候选动作恢复模拟器并跟随策略得到蒙特卡洛回报；(b) Kendall tau 比较两种排序。"""
    W, H = A.TEXTWIDTH, 1.9
    fig, ax = canvas(W, H)
    DASH = (0, (3, 2))
    t(ax, 1.62, H - .1, r"\textbf{(a) Monte Carlo action values}", 7.6)
    ax.add_patch(plt.Circle((.22, .95), .07, fc=BLUE, ec=INK, lw=.7, zorder=3))
    t(ax, .22, .74, r"state $s$", 6.3)
    ys = [1.45, 1.1, .45]
    labs = [r"$a_1=\pi(s)$", r"$a_2$", r"$a_{16}$"]
    rng = np.random.default_rng(3)
    for k, (y, lab) in enumerate(zip(ys, labs)):
        arr(ax, .3, .95 + (y - .95) * .12, .62, y, lw=.8, ms=5)
        t(ax, .66, y, lab, 6.3, ha="left")
        xs = np.linspace(1.2, 2.25, 60)
        w = np.cumsum(rng.normal(0, .012, 60)); w -= w[0]
        ax.plot(xs, y + w + .03 * np.sin(xs * 14 + k), color="#555555", lw=.7)
        t(ax, 2.33, y, r"$G_{%s}$" % ("1" if k == 0 else "2" if k == 1 else "16"), 6.5, ha="left")
    t(ax, .7, .78, r"$\vdots$", 7); t(ax, 1.72, .78, r"$\vdots$", 7)
    t(ax, 1.72, 1.66, r"restore $s$, execute $a_j$, follow $\pi$ for 199 steps", 6.0, MUTED)
    t(ax, .05, .2, r"$\pi(s)$ + 15 perturbations", 5.9, MUTED, ha="left")
    t(ax, 2.35, .2, r"$G_j=\sum_{k<200}\gamma^k r_k\approx Q^\pi(s,a_j)$", 6.2)
    vsep(ax, 3.32, .05, H - .05)
    # (b) Kendall tau
    t(ax, 4.24, H - .1, r"\textbf{(b) Rank agreement}", 7.6)
    xl, xr = 3.78, 4.7
    t(ax, xl, 1.6, r"by $\widehat Q(s,a_j)$", 6.4); t(ax, xr, 1.6, r"by $G_j$", 6.4)
    orderQ = ["A", "B", "C", "D"]; orderG = ["B", "A", "C", "D"]
    yy = [1.42, 1.19, .96, .73]
    for i, a in enumerate(orderQ):
        j = orderG.index(a)
        c = GRAD if a in ("A", "B") else INK
        ax.plot([xl + .12, xr - .12], [yy[i], yy[j]], color=c, lw=.8, ls=DASH if c == GRAD else "-")
        t(ax, xl, yy[i], r"$a_%s$" % "1234"[i], 6.5); t(ax, xr, yy[j], r"$a_%s$" % "1234"[i], 6.5)
    t(ax, 4.24, .4, r"$\tau=\dfrac{C-D}{\binom{J}{2}}$", 7.0)
    t(ax, 4.24, .17, r"$C$/$D$: concordant/discordant pairs", 5.8, MUTED)
    t(ax, 4.24, .05, r"$J=16$ per state, 64 states", 5.8, MUTED)
    A.save(fig, "ranking_protocol")


def supermimic_schematic():
    """SuperMimic：世界模型中想象 H 步，actor 经 BPTT 更新，末端价值 gamma^H V(s_H)；只替换 critic。"""
    W, H = A.TEXTWIDTH, 1.7
    fig, ax = canvas(W, H)
    DASH = (0, (3, 2))
    xs = [.35, 1.15, 1.95, 3.05]
    labs = [r"$s_0$", r"$s_1$", r"$s_2$", r"$s_H$"]
    y = 1.0
    for x, lab in zip(xs, labs):
        ax.add_patch(plt.Circle((x, y), .11, fc=BLUE, ec=INK, lw=.7, zorder=3)); t(ax, x, y, lab, 6.6, zorder=4)
    for k in range(2):
        x0, x1 = xs[k], xs[k + 1]
        box(ax, (x0 + x1) / 2 - .17, y - .1, .34, .2, "WM", fc=GRAYF, size=5.9)
        arr(ax, x0 + .11, y, (x0 + x1) / 2 - .17, y, ms=4.5); arr(ax, (x0 + x1) / 2 + .17, y, x1 - .11, y, ms=4.5)
        xm = (x0 + x1) / 2
        box(ax, xm - .14, y + .32, .28, .2, r"$\pi$", fc=ORANGE, size=6.2)
        ax.plot([x0, x0], [y + .11, y + .42], color=INK, lw=.9, zorder=4)
        arr(ax, x0, y + .42, xm - .14, y + .42, ms=4.5)
        arr(ax, xm, y + .32, xm, y + .1, ms=4.5)
        t(ax, xm + .05, y + .21, r"$a_%d$" % k, 5.9, ha="left")
        t(ax, (x0 + x1) / 2, y - .25, r"$r_%d$" % k, 6.3)
    t(ax, 2.5, y, r"$\cdots$", 8)
    arr(ax, 2.08, y, 2.35, y, ms=4); arr(ax, 2.65, y, 2.94, y, ms=4)
    t(ax, 1.7, 1.66, r"\textbf{(a) Imagined rollout of $H$ steps}", 7.6)
    # 演员目标与 BPTT
    t(ax, 1.7, .38, r"actor maximizes $\sum_{t<H}\gamma^t r_t+\gamma^H V(s_H)$", 6.4)
    ax.annotate("", xy=(.35, .55), xytext=(3.05, .55), arrowprops=dict(arrowstyle="-|>", color=GRAD, lw=.85,
                ls=DASH, mutation_scale=6, shrinkA=0, shrinkB=0))
    t(ax, 1.7, .63, r"\textit{gradient through the rollout (BPTT)}", 5.9, GRAD)
    # critic
    vsep(ax, 3.4, .05, H - .05)
    t(ax, 4.28, 1.66, r"\textbf{(b) Critic: the only change}", 7.6)
    arr(ax, 3.16, y, 3.55, y, ms=5)
    box(ax, 3.55, .82, .5, .36, "trunk", fc=BLUE, size=6.3)
    box(ax, 4.2, .82, .78, .36, "101 logits\n" + r"$V=\mathbf{v}^{\!\top}p$", fc=ORANGE, size=6.0)
    arr(ax, 4.05, 1.0, 4.2, 1.0, ms=4.5)
    box(ax, 3.62, .22, 1.36, .3, r"CE on two-hot of $\lambda$-return", fc="white", ec=GRAD, ls=DASH, size=6.0)
    arr(ax, 4.59, .52, 4.59, .82, color=GRAD, ls=DASH)
    arr(ax, 3.8, .52, 3.8, .82, color=GRAD, ls=DASH)
    t(ax, 4.3, 1.32, r"\textit{scalar baseline: one output, MSE}", 5.8, MUTED)
    A.save(fig, "supermimic_schematic")


def main():
    plt.rcParams["text.latex.preamble"] = r"\usepackage{amsmath,amssymb,xcolor}"
    e0 = A.load("outputs/robust_final_eval/summary.json")
    norm = A.load("outputs/robust_final_eval/normalization_sensitivity.json")
    teaser(e0, norm)
    overview()
    routing()
    probe_protocol()
    ranking_protocol()
    supermimic_schematic()
    print("scientific schematics written")


if __name__ == "__main__":
    main()
