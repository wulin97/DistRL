#!/usr/bin/env python3
"""梯度路由干预示意图（对应 gradient_paths.py 的变体）与更新路径表。

图：(a) 辅助头共享 trunk；(b) 拆分 critic 的参数块分配。与 overview/teaser 同一绘图风格。
表：tables/routing_routes.tex，逐变体列出控制头、trunk 更新与 head 更新（原图 (c) 改为 LaTeX 表）。
"""
import matplotlib.pyplot as plt
import build_paper_assets as A
from schematic_primitives import canvas, rbox, arrow, t, INK, MUTED

GRAD = A.COLORS["mean_ce"]
plt.rcParams["text.latex.preamble"] = r"\usepackage{amsmath,amssymb}"


def node(ax, x, y, w, h, label, fc="white", ec="#8a8a8a"):
    rbox(ax, x, y, w, h, ec, fc=fc, lw=.7, r=.05)
    t(ax, x + w / 2, y + h / 2, label, 6.6, linespacing=1.1)


def grad(ax, x0, y0, x1, y1, rad=0.):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=GRAD, lw=.8, ls=(0, (3, 2)), mutation_scale=6,
                                shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}"), zorder=3)


W, H = A.TEXTWIDTH, 1.62
fig, ax = canvas(W, H)
# (a) 辅助头
t(ax, .05, H - .1, r"\textbf{(a)} Auxiliary head: two losses share the trunk", 7.4, ha="left")
node(ax, .08, .62, .62, .36, "Shared\ntrunk $\\omega$")
node(ax, 1.08, 1.02, .72, .3, "Scalar head")
node(ax, 1.08, .2, .72, .36, "Auxiliary\ncat.\\ head")
node(ax, 2.16, 1.02, .58, .3, "$Q$ for\ncontrol", fc="#eef3f8")
arrow(ax, .7, .9, 1.08, 1.12, lw=.7, ms=6)
arrow(ax, .7, .7, 1.08, .42, lw=.7, ms=6)
arrow(ax, 1.8, 1.17, 2.16, 1.17, lw=.7, ms=6)
grad(ax, 1.2, 1.02, .52, .98, rad=.25)
grad(ax, 1.2, .2, .45, .62, rad=-.35)
t(ax, 1.44, 1.39, "main loss: Huber", 6.0, MUTED)
t(ax, 1.44, .08, "aux.\\ loss: CE / Exp-Huber / Brier", 6.1, MUTED)
ax.plot([2.93, 2.93], [.1, H - .2], color="#dddddd", lw=.6)
# (b) 拆分 critic
x0 = 3.05
t(ax, x0, H - .1, r"\textbf{(b)} Split critic: losses assigned to blocks", 7.4, ha="left")
node(ax, x0 + .02, .62, .56, .36, "Trunk $\\omega$")
node(ax, x0 + .8, .62, .62, .36, "Cat.\\ head $\\psi$")
node(ax, x0 + 1.62, .65, .46, .3, "$Q$ for\ncontrol", fc="#eef3f8")
arrow(ax, x0 + .58, .8, x0 + .8, .8, lw=.7, ms=6)
arrow(ax, x0 + 1.42, .8, x0 + 1.62, .8, lw=.7, ms=6)
node(ax, x0 + .78, 1.14, .66, .22, "head loss A", fc="#fbeee9", ec=GRAD)
node(ax, x0 - .04, .14, .68, .22, "trunk loss B", fc="#fbeee9", ec=GRAD)
grad(ax, x0 + 1.11, 1.14, x0 + 1.11, .98)
grad(ax, x0 + .3, .36, x0 + .3, .62)
t(ax, x0 + 1.5, 1.25, r"input $\mathrm{sg}(h_\omega)$", 5.8, MUTED, ha="left")
t(ax, x0 + .7, .25, r"head $\mathrm{sg}(\psi)$", 5.8, MUTED, ha="left")
ax.plot([x0 + 1.45, x0 + 1.68], [.32, .32], color="#555555", lw=.7)
t(ax, x0 + 1.72, .32, "value", 5.6, MUTED, ha="left")
ax.plot([x0 + 1.45, x0 + 1.68], [.17, .17], color=GRAD, lw=.8, ls=(0, (3, 2)))
t(ax, x0 + 1.72, .17, "loss update", 5.6, MUTED, ha="left")
A.save(fig, "gradient_routing_schematic")

# 更新路径表（原图 (c)）
CE = r"\textcolor{cered}{CE}"
rows = [("Huber", "scalar", "Huber", "Huber"),
        ("MeanCE", "categorical", CE, CE),
        ("CE-Trunk", "scalar", r"Huber $+\,\kappa$\," + CE, r"Huber; aux.\ $\kappa$\," + CE),
        ("CE-Trunk-Ctrl", "scalar", r"Huber $+\,\kappa$\,Exp-Huber", r"Huber; aux.\ $\kappa$\,Exp-Huber"),
        ("Brier-aux", "scalar", r"Huber $+\,\kappa$\,Brier", r"Huber; aux.\ $\kappa$\,Brier"),
        ("CE-Head", "categorical", "Exp-Huber", CE),
        ("Brier head / CE trunk", "categorical", CE, "Brier"),
        ("CE head / Brier trunk", "categorical", "Brier", CE)]
lines = [r"\begin{tabular}{@{}llll@{}}", r"\toprule",
         r"Variant & Control head & Trunk update & Head update \\", r"\midrule"]
lines += [" & ".join(r) + r" \\" for r in rows]
lines += [r"\bottomrule", r"\end{tabular}"]
(A.TAB / "routing_routes.tex").write_text("\n".join(lines) + "\n")
import build_schematics  # 图改由科学示意图风格的版本绘制
build_schematics.routing()
print("routing schematic and table written")
