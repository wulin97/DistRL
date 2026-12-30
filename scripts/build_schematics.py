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
    t(ax, 1.78, H - .1, r"\textbf{(a) One comparison, three changes}", 7.2)
    cx = {"head": 1.52, "out": 2.14, "loss": 2.74, "tgt": 3.24}
    heads = [("head", 1, "representation", CAT), ("loss", 2, "loss", CAT), ("tgt", 3, "backup", DIST)]
    for key, k, lab, c in heads:
        ax.add_patch(plt.Circle((cx[key], 1.88), .062, fc="white", ec=c, lw=.8, zorder=3))
        t(ax, cx[key], 1.88, r"\textbf{%d}" % k, 6.2, c, zorder=4)
        t(ax, cx[key], 1.72, r"\textbf{%s}" % lab, 6.6, c)
        ax.plot([cx[key], cx[key]], [.36, 1.6], color=c, lw=.5, ls=(0, (2, 2)), alpha=.7, zorder=0)
    WHITE = dict(fc="white", ec="none", pad=1.2)   # 遮住标签后面的竖虚线
    rows = [(1.27, "huber", "Huber", "scalar\noutput", glyph_scalar, r"$\widehat Q$", "Huber", r"$y$", None),
            (.62, "c51", "C51", "categ.\noutput", glyph_hist, r"$p$", "CE", r"$m$", glyph_hist)]
    for y, key, name, head, glyph, out, loss, tgt, tg in rows:
        t(ax, .04, y, r"\textbf{%s}" % name, 7.4, A.COLORS[key], ha="left")
        t(ax, .6, y, r"$s,a$", 6.8)
        box(ax, .76, y - .15, .42, .3, "shared\nlayers", fc=BLUE, size=6.2)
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
            t(ax, cx["tgt"], y - .2, tgt, 6.6, bbox=WHITE)
        else:
            t(ax, cx["tgt"], y, tgt, 7.0, bbox=WHITE)
        arr(ax, cx["tgt"] - .18, y, cx["loss"] + .22, y, ms=5)
    t(ax, 1.8, .16, r"\textit{Same shared layers; the actor uses only the mean of the prediction.}",
      6.2, MUTED)
    vsep(ax, 3.49, .05, H - .05)
    t(ax, 3.57, H - .1, r"\textbf{(b) Where the gain appears}", 7.2, ha="left")
    sub = fig.add_axes([3.86 / W, .36 / H, 1.26 / W, 1.48 / H])
    lad = A.load("outputs/robust_final_eval/ladder_summary.json")["all12"]
    ms = ("huber", "cat_huber", "mean_ce", "c51")
    for i, m in enumerate(ms):
        A.errorbar(sub, i, lad["iqm"][m], A.COLORS[m], marker=A.MARKERS[m], size=4.8)
    sub.set_xticks(range(4)); sub.set_xticklabels(["Huber", "Cat-\nHuber", "Mean-\nCE", "C51"], fontsize=6.2, linespacing=1.0)
    sub.tick_params(axis="x", length=0, top=False, pad=2); sub.tick_params(axis="y", labelsize=6.2)
    sub.set_xlim(-.5, 3.5); sub.set_ylim(.6, 1.1); sub.set_yticks([.6, .7, .8, .9, 1.0])
    sub.set_ylabel("IQM, return/1000", fontsize=6.4, labelpad=.5); sub.grid(axis="x", visible=False)
    diffs = (lad["iqm_difference"]["cat_huber-huber"], lad["iqm_difference"]["mean_ce-cat_huber"],
             norm["scales"]["divide_1000"]["all12"]["iqm_differences"]["c51_minus_mean_ce"])
    for i, (r, c) in enumerate(zip(diffs, (CAT, CAT, DIST))):      # 三级阶梯对应 (a) 中的变化 1、2、3
        sig = r["ci95"][0] > 0 or r["ci95"][1] < 0
        sub.plot([i + .1, i + .1, i + .9, i + .9], [.945, .957, .957, .945], color=c, lw=.8)
        sub.text(i + .5, .985, (r"$\mathbf{%s}$" if sig else r"$%s$") % f"{r['estimate']:+.3f}".replace("0.", ".", 1), fontsize=5.4,
                 color=c, ha="center", va="center")
        sub.plot(i + .5, 1.05, "o", ms=7.5, mfc="white", mec=c, mew=.8, clip_on=False)
        sub.text(i + .5, 1.049, r"\textbf{%d}" % (i + 1), fontsize=5.8, color=c, ha="center", va="center", zorder=6)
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


def overview_v2(out="overview_v3", secs=(r"\S3", r"\S4", r"\S5", r"\S6")):
    """引言四段对应的四行，前三行逐层放大：(a) 哪一步带来提升 -> (b) 为什么是 CE -> (c) 信号从 loss 到 actor；(d) 其他 agent。
    (b) 的箭头是 -dL/dlogit 的精确值：CE 为 m-p，Brier 为 2F(p)(m-p)。"""
    from matplotlib.patches import Polygon
    W, H = A.TEXTWIDTH, 2.47
    D = .68                                       # (d) 行的高度，画在 y<0
    fig, ax = canvas(W, H + D); ax.set_ylim(-D, H)
    L, R = .86, W - .03
    bh = .25
    CE, BR = A.COLORS["mean_ce"], A.COLORS["cat_brier"]

    def mbox(x, y, w, m, h=bh, lab=None, lw=.85, size=6.6):
        box(ax, x - w / 2, y - h / 2, w, h, r"\textbf{%s}" % (lab or A.NAMES[m]), color=A.COLORS[m],
            fc=_tint(A.COLORS[m], .13), size=size, lw=lw)

    def gutter(top, tag, l1, l2, sec):
        t(ax, .02, top - .09, r"\textbf{(%s)}" % tag, 8.0, ha="left")
        t(ax, .02, top - .26, r"\textbf{%s}" % l1, 6.4, ha="left")
        t(ax, .02, top - .38, r"\textbf{%s}" % l2, 6.4, ha="left")
        t(ax, .02, top - .51, sec, 5.9, MUTED, ha="left")

    def frame(y0, y1):
        box(ax, L, y0, R - L, y1 - y0, fc=_tint(CAT, .05), ec=_tint(CAT, .55), lw=.7, z=0)

    def zoom(a0, a1, yt, yb):
        ax.add_patch(Polygon([(a0, yt), (a1, yt), (R, yb), (L, yb)], closed=True,
                             fc=_tint(CAT, .09), ec="none", zorder=.5))
        for xa, xb in ((a0, L), (a1, R)):
            ax.plot([xa, xb], [yt, yb], color=_tint(CAT, .55), lw=.7, ls=(0, (3, 2)), zorder=.6)

    # (a) 哪一步
    y1, w1 = H - .38, .68
    X = list(np.linspace(L + .36, R - .36, 4))
    for x, m in zip(X, ("huber", "cat_huber", "mean_ce", "c51")):
        mbox(x, y1, w1, m)
    for k, (up, dn, c, lw, ms, sz) in enumerate((("(1) representation", "no gain", MUTED, .8, 6, 6.0),
                                                ("(2) loss", "most of the gain", CAT, 2.4, 11, 7.2),
                                                ("(3) backup", "small gain", MUTED, .8, 6, 6.0))):
        arr(ax, X[k] + w1 / 2, y1, X[k + 1] - w1 / 2, y1, color=c, lw=lw, ms=ms)
        xm = (X[k] + X[k + 1]) / 2
        t(ax, xm, y1 + .225, r"\textbf{%s}" % up if k == 1 else up, sz, c)
        t(ax, xm, y1 - .21, r"\textbf{%s}" % dn if k == 1 else dn, 6.3 if k == 1 else 6.0, c)
    gutter(H - .03, "a", "Where is", "the gain?", secs[0])

    # (b) 为什么是 CE：同一预测、同一目标，左 Brier 右 CE；箭头 = 目标原子上的 logit 推力（精确值，同一比例）
    b0, b1 = .73, H - .88
    frame(b0, b1); zoom(X[1] + w1 / 2, X[2] - w1 / 2, y1 - .3, b1)
    p = np.array([.02, .10, .42, .32, .09, .03, .02]); m = np.array([0, 0, 0, 0, 0, .62, .38])
    g_ce = p - m
    g_br = 2 * (p * g_ce - p * (p @ g_ce))
    cw = 1.42; xc2 = R - .08 - cw; xc1 = xc2 - .26 - cw
    cy0, cy1 = b0 + .06, b1 - .22
    base, sc = cy0 + .19, .45
    for x0, c, name, g, msg in ((xc1, BR, "Brier score", g_br, "push fades"), (xc2, CE, "CE", g_ce, "keeps pushing")):
        box(ax, x0, cy0, cw, cy1 - cy0, fc="white", ec=c, lw=1.0)
        t(ax, x0 + .08, cy1 - .1, r"\textbf{%s}" % name, 7.0, c, ha="left")
        xs = x0 + .17 + np.arange(7) * (cw - .34) / 6; bw = .12
        for k in range(7):
            ax.add_patch(plt.Rectangle((xs[k] - bw / 2, base), bw, sc * p[k], fc="#c4c8cc", ec="none", zorder=3))
            if m[k] > 0:
                ax.add_patch(plt.Rectangle((xs[k] - bw / 2, base), bw, sc * m[k], fc="none", ec=INK, lw=.7,
                                           ls=(0, (2, 1.5)), zorder=3))
                d = -sc * g[k]; hl = min(.075, .6 * d)
                ax.arrow(xs[k], base + sc * p[k], 0, d, width=.018, head_width=min(.075, 2.2 * hl), head_length=hl,
                         length_includes_head=True, fc=c, ec="none", zorder=5)
        ax.plot([x0 + .08, x0 + cw - .08], [base, base], color=INK, lw=.7, zorder=4)
        t(ax, x0 + cw / 2, cy0 + .09, r"\textbf{%s}" % msg, 6.4, c)
    t(ax, (xc1 + cw + xc2) / 2, (cy0 + cy1) / 2, "vs.", 7.0)
    xr, wr = xc2 + cw / 2, cw
    # 横跨两框的归类：同为 strictly proper scoring rule
    yh = b1 - .105; xm = (xc1 + xc2 + cw) / 2
    t(ax, xm, yh, r"\textbf{strictly proper scoring rules: same optimum}", 6.5)
    half = 1.3
    for xa, xb in ((xc1, xm - half), (xm + half, xc2 + cw)):
        ax.plot([xa, xb], [yh, yh], color=INK, lw=.6, zorder=3)
    for xa in (xc1, xc2 + cw):
        ax.plot([xa, xa], [yh, yh - .07], color=INK, lw=.6, zorder=3)
    # 图例
    lx = L + .08; ly = b1 - .15
    t(ax, lx, ly, r"\textbf{Same critic,}", 6.4, ha="left"); t(ax, lx, ly - .13, r"\textbf{same target}", 6.4, ha="left")
    ax.add_patch(plt.Rectangle((lx, ly - .325), .1, .1, fc="#c4c8cc", ec="none", zorder=3))
    ax.add_patch(plt.Rectangle((lx, ly - .455), .1, .1, fc="none", ec=INK, lw=.7, ls=(0, (2, 1.5)), zorder=3))
    ax.annotate("", (lx + .05, ly - .48), (lx + .05, ly - .59),
                arrowprops=dict(arrowstyle="-|>,head_width=.1,head_length=.16", color=INK, lw=1.2, shrinkA=0, shrinkB=0), zorder=5)
    for k, lab in enumerate(("prediction", "target", "push of loss")):
        t(ax, lx + .17, ly - .275 - .13 * k, lab, 6.1, ha="left")
    gutter(b1, "b", "Why", "CE?", secs[1])

    # (c) critic 内部
    c0, c1 = .04, .56; y3 = .215; w3 = .86
    frame(c0, c1); zoom(xr - wr / 2, xr + wr / 2, b0, c1)
    w3 = .68; X3 = list(np.linspace(L + .42, R - .42, 5)); y3 = .215
    for x, lab, top, fc, ec, ls, c in zip(X3, (r"\textbf{CE signal}", "optimizer", "shared layers", "ranking of\nactions", "actor"),
                                          ("", "still faster", "better features", "more accurate", ""),
                                          ("white", GRAYF, BLUE, ORANGE, GRAYF), (GRAD,) + ("#2b2b2b",) * 4,
                                          ((0, (3, 2)), "-", "-", "-", "-"), (GRAD,) + (INK,) * 4):
        box(ax, x - w3 / 2, y3 - bh / 2, w3, bh, lab, fc=fc, ec=ec, ls=ls, size=6.3, color=c, lw=.85)
        if top: t(ax, x, y3 + .225, r"\textbf{%s}" % top, 6.2, CAT)
    for k in range(4):
        arr(ax, X3[k] + w3 / 2, y3, X3[k + 1] - w3 / 2, y3, color=GRAD if k == 0 else INK, lw=1.0, ms=6)
    gutter(c1, "c", "What does", "CE change?", secs[2])

    # (d) 其他 agent：三者并列，放在同一个框里，不用箭头
    d0, d1 = -D + .03, -.12; y4, w4 = d0 + .175, .96
    frame(d0, d1)
    t(ax, L + .08, (d0 + d1) / 2 + .065, r"\textbf{CE helps}", 6.4, CAT, ha="left")
    t(ax, L + .08, (d0 + d1) / 2 - .065, r"\textbf{in all three}", 6.4, CAT, ha="left")
    for x, lab, sub in zip(np.linspace(L + 1.33, R - .56, 3), ("TD3-style", "SAC", "SuperMimic"),
                           ("deterministic policy", "stochastic policy", "model-based")):
        box(ax, x - w4 / 2, y4 - bh / 2, w4, bh, r"\textbf{%s}" % lab, fc="white", size=6.6, lw=.85)
        t(ax, x, y4 + .225, sub, 6.0, MUTED)
    gutter(-.12, "d", "Does it", "carry over?", secs[3])
    ax.plot([.79, .79], [-D + .04, H - .04], color=SEP, lw=.6, ls=(0, (4, 3)))
    A.save(fig, out)


def ladder():
    """3.1 的梯子，画法与图 2 一致：顶部彩色方法框，箭头上写改变的部分；下面三行为预测 / 损失 / 目标，
    只有改变的一格加红框。预测为浅灰柱，目标为虚线柱。两热与 C51 目标由同一分布算出，均值相同（三角标均值）。"""
    W, H = A.TEXTWIDTH, 2.3
    fig, ax = canvas(W, H)
    p = np.array([.03, .12, .30, .28, .17, .07, .03])
    q = np.array([0, .02, .08, .15, .25, .28, .22]); idx = np.arange(7)
    y = float(q @ idx); lo = int(y); two = np.zeros(7); two[lo], two[lo + 1] = lo + 1 - y, y - lo
    ms = ("huber", "cat_huber", "mean_ce", "c51")
    L, cw, w1 = .8, .96, .72
    X = np.linspace(L + cw / 2, W - .03 - cw / 2, 4)
    rows = {"prediction": (1.26, .48), "loss": (.86, .32), "target": (.2, .58)}     # 下边, 高
    for lab, (y0, h) in rows.items():
        t(ax, .02, y0 + h / 2, r"\textbf{%s}" % lab, 6.8, ha="left")
    for yy in (1.22, .82):
        ax.plot([L, W - .03], [yy, yy], color="#dddddd", lw=.5, zorder=0)

    def dist(x, y0, v, mean, sc, target):
        xs = x + (idx - 3) * .125; base = y0 + .12; bw = .1
        xm = xs[0] + mean * .125
        ax.plot([x - cw / 2 + .06, x + cw / 2 - .06], [base, base], color=INK, lw=.7, zorder=4)
        kw = dict(fc="white", ec=INK, lw=.7, ls=(0, (2, 1.5))) if target else dict(fc="#c4c8cc", ec="none")
        if v is None:
            ax.plot([xm], [base], "o", ms=5, zorder=5, mfc="white" if target else "#a9aeb3", mec=INK, mew=.7)
        else:
            for xx, a in zip(xs, v):
                if a > 0: ax.add_patch(plt.Rectangle((xx - bw / 2, base), bw, a * sc, zorder=3, **kw))
        ax.plot([xm], [base - .065], "^", color=INK, ms=2.8, zorder=5)

    yb, bh = 1.98, .23
    hot = {1: "prediction", 2: "loss", 3: "target"}
    steps = ("(1) representation", "(2) loss", "(3) backup")
    for i, m in enumerate(ms):
        x = X[i]
        box(ax, x - w1 / 2, yb - bh / 2, w1, bh, r"\textbf{%s}" % A.NAMES[m], color=A.COLORS[m],
            fc=_tint(A.COLORS[m], .13), size=6.8, lw=.85)
        if i:
            arr(ax, X[i - 1] + w1 / 2, yb, x - w1 / 2, yb, lw=1.0, ms=7)
            t(ax, (X[i - 1] + x) / 2, yb + .22, r"\textbf{%s}" % steps[i - 1], 6.4, GRAD)
            y0, h = rows[hot[i]]
            box(ax, x - cw / 2, y0, cw, h, fc=_tint(GRAD, .07), ec=_tint(GRAD, .7), lw=.8, ls=(0, (5, 2.5)), z=1)
        dist(x, rows["prediction"][0], None if i == 0 else p, float(p @ idx), .95, False)
        y0, h = rows["loss"]; c = GRAD if hot.get(i) == "loss" else INK
        t(ax, x, y0 + .215, r"\textbf{%s}" % ("Huber" if i < 2 else "CE"), 6.8, c)
        t(ax, x, y0 + .09, "on the mean" if i < 2 else "on all atoms", 6.2, GRAD if hot.get(i) == "loss" else MUTED)
        y0, h = rows["target"]
        dist(x, y0, None if i < 2 else (two if i == 2 else q), y, .47, True)
        t(ax, x - cw / 2 + .06, y0 + h - .085, ("number $y$", "number $y$", "$y$ on two atoms", r"\textbf{distribution}")[i],
          6.2, GRAD if i == 3 else MUTED, ha="left")
    ax.plot([L + .06], [.08], "^", color=INK, ms=3.2)
    t(ax, L + .14, .08, "mean: the only part of the prediction that the actor uses", 6.2, ha="left")
    A.save(fig, "ladder")


# ------------------------------------------------------------------ 图 7
def routing():
    W, H = A.TEXTWIDTH, 1.62
    fig, ax = canvas(W, H)
    DASH, yc, lt, lb = (0, (3, 2)), .78, 1.2, .06            # 中线；上、下 loss 框的下边
    g = dict(color=GRAD, ls=DASH, lw=.8, ms=6); k = dict(lw=.8, ms=6)
    # (a) 辅助输出层
    t(ax, 1.45, H - .09, "(a) An auxiliary output layer", 8.2)
    t(ax, .06, yc, r"$s,a$", 6.8)
    box(ax, .3, yc - .17, .55, .34, "shared\n" + r"layers $h_\omega$", fc=BLUE, size=6.4)
    box(ax, 1.06, .88, .86, .23, "output layer", fc=ORANGE, size=6.4)
    box(ax, 1.06, .42, .86, .3, "auxiliary\noutput layer", fc=ORANGE, size=6.4)
    arr(ax, .16, yc, .3, yc, **k)
    arr(ax, .85, yc + .07, 1.06, .995, **k); arr(ax, .85, yc - .07, 1.06, .57, **k)
    arr(ax, 1.92, .995, 2.07, .995, **k)
    t(ax, 2.1, .995, r"$\widehat Q$: actor, target", 6.4, ha="left")
    t(ax, 2.0, .57, "not used by\nthe actor", 6.2, MUTED, ha="left", linespacing=1.15)
    box(ax, 1.1, lt, .78, .2, r"$\mathrm{Huber}(\widehat Q-y)$", ec=GRAD, ls=DASH, size=6.4)
    box(ax, .8, lb, 1.38, .2, r"CE, Brier or Huber on $p^{\mathrm{aux}}$", ec=GRAD, ls=DASH, size=6.4)
    arr(ax, 1.49, lt, 1.49, 1.11, **g); arr(ax, 1.49, lb + .2, 1.49, .42, **g)
    arr(ax, 1.1, lt + .1, .575, yc + .17, rad=.3, **g); arr(ax, .8, lb + .1, .575, yc - .17, rad=-.3, **g)
    vsep(ax, 2.92, .05, H - .02)
    # (b) 两部分分别用不同 loss
    x0 = 3.02
    t(ax, (2.92 + W) / 2, H - .09, "(b) Separate losses", 8.2)
    t(ax, x0 + .06, yc, r"$s,a$", 6.8)
    box(ax, x0 + .27, yc - .17, .56, .34, "shared\n" + r"layers $h_\omega$", fc=BLUE, size=6.4)
    box(ax, x0 + 1.02, yc - .17, .5, .34, "output\n" + r"layer $\ell_\psi$", fc=ORANGE, size=6.4)
    arr(ax, x0 + .16, yc, x0 + .27, yc, **k); arr(ax, x0 + .83, yc, x0 + 1.02, yc, **k); arr(ax, x0 + 1.52, yc, x0 + 1.68, yc, **k)
    t(ax, x0 + 1.7, yc, r"$\widehat Q=\mathbf{v}^{\!\top}p$", 6.4, ha="left")
    box(ax, x0 + .99, lt, .56, .2, r"loss $S_B$", ec=GRAD, ls=DASH, size=6.4)
    box(ax, x0 + .27, lb, .56, .2, r"loss $S_A$", ec=GRAD, ls=DASH, size=6.4)
    arr(ax, x0 + 1.27, lt, x0 + 1.27, yc + .17, **g); arr(ax, x0 + .55, lb + .2, x0 + .55, yc - .17, **g)
    # 图例
    for y, c, ls, lab in ((.26, INK, "-", "forward pass"), (.1, GRAD, DASH, "loss gradient")):
        ax.plot([x0 + 1.24, x0 + 1.44], [y, y], color=c, lw=.8, ls=ls)
        t(ax, x0 + 1.49, y, lab, 6.2, MUTED, ha="left")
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


def refit_protocol():
    """第 5.1 节：同一个旧 critic、同一批数据与目标、同一优化器，只换损失，比较剩余误差。方框尺寸与图 2、3 一致。"""
    W, H = 4.46, .96                              # 比正文窄，以 .86\linewidth 插入，不与下方结果图争宽度
    fig, ax = canvas(W, H)
    yt, ym, yb, h = .60, .41, .22, .22
    CE, BR = A.COLORS["mean_ce"], A.COLORS["cat_brier"]
    for x, lab in ((.50, "same for both losses"), (1.57, "only the loss differs"), (2.43, "same optimizer"),
                   (3.18, "refitted critic"), (4.05, "remaining error")):
        t(ax, x, H - .06, lab, 6.0, MUTED)
    ys = (ym + .27, ym, ym - .27)
    for y, a, fc in zip(ys, (r"old critic $\theta_{\mathrm{old}}$", r"transitions $\mathcal{D}$", r"later targets $y'$"), (BLUE, GRAYF, GRAYF)):
        box(ax, .02, y - .1, .96, .2, a, fc=fc, size=6.4)
    hx = 1.10
    for y in ys: ax.plot([.98, hx], [y, y], color=INK, lw=.8)
    ax.plot([hx, hx], [ys[2], ys[0]], color=INK, lw=.8)
    for y, n, c, sup in ((yt, "CE", CE, "CE"), (yb, "Brier", BR, "Brier")):
        arr(ax, hx, y, 1.29, y, lw=.8, ms=6)
        box(ax, 1.29, y - h / 2, .56, h, r"\textbf{%s}" % n, color=c, fc=_tint(c, .13), size=6.8, lw=.85)
        arr(ax, 1.85, y, 2.16, y, lw=.8, ms=6); arr(ax, 2.7, y, 2.94, y, lw=.8, ms=6)
        box(ax, 2.94, y - h / 2, .48, h, r"$\theta_t^{\mathrm{%s}}$" % sup, fc=BLUE, size=6.8)
        arr(ax, 3.42, y, 3.66, y, lw=.8, ms=6)
        box(ax, 3.66, y - h / 2, .78, h, r"$e_t=|\widehat Q-y'|$", size=6.4)
    box(ax, 2.16, yb - h / 2, .54, yt - yb + h, "SGD\nor\nAdam", fc=ORANGE, size=6.4)
    A.save(fig, "refit_protocol")


def ranking_flow():
    """第 5.3 节：同一状态下的 16 个动作，critic 与模拟器各自给出数值，再用 Kendall's tau 比较两个顺序。画法与图 8 一致。"""
    W, H = A.TEXTWIDTH, .94
    fig, ax = canvas(W, H)
    yt, yb = .6, .2; ym = (yt + yb) / 2
    for x, lab in ((.45, "own policy"), (1.27, "nearby actions"), (2.95, "two ways to value each action"), (4.63, "same order?")):
        t(ax, x, H - .07, lab, 6.2, MUTED)
    box(ax, .16, ym - .125, .58, .25, r"state $s$", fc=GRAYF, size=6.4)
    arr(ax, .74, ym, .9, ym, lw=.8, ms=6)
    box(ax, .9, ym - .17, .74, .34, r"$a_1=\pi_\phi(s)$" + "\n" + r"$a_2,\ldots,a_{16}$", fc=GRAYF, size=6.4)
    hx, kx = 1.8, 4.08
    ax.plot([1.64, hx], [ym, ym], color=INK, lw=.8); ax.plot([hx, hx], [yb, yt], color=INK, lw=.8)
    for y, h, a, b, fc in ((yt, .25, "critic", r"value $\widehat Q(s,a_j)$", BLUE),
                           (yb, .32, r"simulator: take $a_j$," + "\n" + r"then follow $\pi_\phi$", r"return $G_j$", "white")):
        arr(ax, hx, y, 1.96, y, lw=.8, ms=6)
        box(ax, 1.96, y - h / 2, 1.02, h, a, fc=fc, size=6.4)
        arr(ax, 2.98, y, 3.14, y, lw=.8, ms=6)
        box(ax, 3.14, y - .125, .8, .25, b, fc=fc, size=6.4)
        ax.plot([3.94, kx], [y, y], color=INK, lw=.8)
    ax.plot([kx, kx], [yb, yt], color=INK, lw=.8); arr(ax, kx, ym, 4.24, ym, lw=.8, ms=6)
    box(ax, 4.24, ym - .125, .78, .25, r"Kendall's $\tau$", fc=ORANGE, size=6.4)
    A.save(fig, "ranking_flow")


def main():
    plt.rcParams["text.latex.preamble"] = r"\usepackage{amsmath,amssymb,xcolor}"
    e0 = A.load("outputs/robust_final_eval/summary.json")
    norm = A.load("outputs/robust_final_eval/normalization_sensitivity.json")
    teaser(e0, norm)
    overview()
    overview_v2()
    ladder()
    routing()
    probe_protocol()
    refit_protocol()
    ranking_protocol()
    ranking_flow()
    supermimic_schematic()
    print("scientific schematics written")


if __name__ == "__main__":
    main()
