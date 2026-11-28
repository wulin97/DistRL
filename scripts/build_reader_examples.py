#!/usr/bin/env python3
"""Illustrative encodings and exact binary logit gradients; no experimental data.

与其他论文图同一风格（build_paper_assets 的 usetex 设置与配色），按版心 1:1 绘制。
"""
import matplotlib.pyplot as plt
import numpy as np
import build_paper_assets as A

fig, axes = plt.subplots(1, 2, figsize=(A.TEXTWIDTH, 1.75), gridspec_kw=dict(wspace=.42, width_ratios=[1, 1.15]))

ax = axes[0]
v = np.array([0., 1., 2.])
two_hot = np.array([0., .75, .25])
other = np.array([.375, 0., .625])
assert np.isclose(v @ two_hot, 1.25) and np.isclose(v @ other, 1.25)
ax.bar(v - .17, two_hot, width=.32, color=A.COLORS["mean_ce"], label=r"two-hot of $y=1.25$")
ax.bar(v + .17, other, width=.32, color=A.COLORS["c51"], label="other shape, same mean")
ax.set_xticks(v)
ax.set_xlabel("Atom value $v_k$")
ax.set_ylabel("Target probability")
ax.set_ylim(0, 1.05)
ax.grid(axis="x", visible=False)
ax.legend(frameon=False, fontsize=6.5, loc="upper left", handlelength=1.2)
ax.set_title(r"(a) Vector encoding, scalar information", fontsize=7.3)

ax = axes[1]
eps = np.geomspace(1e-5, .5, 250)
ax.loglog(eps, 1 - eps, color=A.COLORS["mean_ce"], lw=1.3, label=r"CE: $1-\varepsilon$")
ax.loglog(eps, 4 * eps * (1 - eps) ** 2, color=A.COLORS["cat_brier"], lw=1.3,
          label=r"Brier: $4\varepsilon(1-\varepsilon)^2$")
ax.set_xlabel(r"Predicted target probability $\varepsilon$")
ax.set_ylabel(r"$|\partial L/\partial \ell_{\rm target}|$")
ax.set_ylim(1e-5, 3)
ax.legend(frameon=False, fontsize=6.5, loc="lower right")
ax.set_title(r"(b) Correcting an unlikely target atom", fontsize=7.3)
A.save(fig, "reader_examples")
print("reader_examples written")
