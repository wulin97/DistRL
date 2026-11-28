#!/usr/bin/env python3
"""附录 G 补充实验（2026-11-19 服务器结果）的论文表格。

输出：
- tables/trunk_tasks.tex：五个任务上 CE-Trunk / CE-Trunk-Ctrl / Brier-aux 的 AUC 对比（§5.1）
- tables/split_tasks.tex：head/trunk 拆分在 Humanoid-Run、H1-Slide 上的结果（附录 G）
- tables/ranking_trunk.tex：1M 补充 checkpoint 的动作排序 τ（附录 E）
- outputs/trunk_split_summary.json：正文引用的全部数字
差值均为 seed bootstrap 95% 区间（与 analyze_online_tests.py 同一随机种子）。
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/online_tests"))
from analyze_online_tests import boot_diff  # noqa: E402

RES = ROOT / "outputs/server_returns/appg_5090_20261119/appg_results/curves.json"
TAB = ROOT / "paper/tables"
TAB.mkdir(parents=True, exist_ok=True)
curves = json.loads(RES.read_text())
cache = json.loads((ROOT / "paper/learning_curve_data.json").read_text())
GRID = list(range(100_000, 1_000_001, 100_000))


def auc1m(c):
    return sum((c[str(a)] + c[str(b)]) * (b - a) / 2 for a, b in zip(GRID[:-1], GRID[1:])) / (GRID[-1] - GRID[0])


def new(stage, variant, key):
    return {r["job"]["seed"]: r[key] for r in curves.values()
            if r["job"]["stage"] == stage and r["job"]["variant"] == variant}


def new_take(stage, variant):
    return {r["job"]["seed"]: int(bool(r["takeoff_200"])) for r in curves.values()
            if r["job"]["stage"] == stage and r["job"]["variant"] == variant}


def csv_col(path, method, key, seeds, col=None):
    return {int(r["seed"]): float(r[key]) for r in csv.DictReader(open(ROOT / path))
            if r["method"] == method and int(r["seed"]) in seeds}


GP = "outputs/gradient_paths/takeoff_runs.csv"
REP = "outputs/cross_task_replication/rep_dmc5/runs.csv"
TASKS = [
    ("Humanoid-Walk", "50k--500k", {
        "huber": csv_col(GP, "huber", "auc_50k_500k", range(10)),
        "mean_ce": csv_col(GP, "mean_ce", "auc_50k_500k", range(10)),
        "ce_trunk": csv_col(GP, "p1_ce_aux", "auc_50k_500k", range(10)),
        "ctrl": csv_col(GP, "p1_huber_aux", "auc_50k_500k", range(10)),
        "brier_aux": new("appg-x-auxbrier-humanoid-walk", "p1_brier_aux", "auc_50k_500k")}),
    ("Humanoid-Run", "100k--500k", {
        "huber": csv_col(REP, "huber", "auc", range(5)),
        "mean_ce": csv_col(REP, "mean_ce", "auc", range(5)),
        "ce_trunk": csv_col(REP, "p1_ce_aux", "auc", range(5)),
        "ctrl": new("appg-x-trunkctrl-humanoid-run", "p1_huber_aux", "auc_100k_500k"),
        "brier_aux": new("appg-x-auxbrier-humanoid-run", "p1_brier_aux", "auc_100k_500k")}),
]
for name, tag, env in (("H1-Walk", "h1-walk", "h1hand-walk-v0"), ("H1-Run", "h1-run", "h1hand-run-v0"),
                       ("H1-Slide", "h1-slide", "h1hand-slide-v0")):
    TASKS.append((name, "100k--1M", {
        "huber": {r["seed"]: auc1m(r["curve"]) for r in cache[env]["huber"]},
        "mean_ce": {r["seed"]: auc1m(r["curve"]) for r in cache[env]["mean_ce"]},
        "ce_trunk": new(f"appg-x-trunk-1m-{tag}", "p1_ce_aux", "auc_100k_1m"),
        "ctrl": new(f"appg-x-trunk-1m-{tag}", "p1_huber_aux", "auc_100k_1m"),
        "brier_aux": new(f"appg-x-auxbrier-1m-{tag}", "p1_brier_aux", "auc_100k_1m")}))

CONTRASTS = [("mean_ce", "huber"), ("ce_trunk", "huber"), ("ce_trunk", "ctrl"), ("brier_aux", "ce_trunk"),
             ("brier_aux", "ctrl")]


def cell(est, ci, digits=0):
    sig = ci[0] > 0 or ci[1] < 0
    f = f"{{:+.{digits}f}}"
    core = f.format(est)
    core = r"\mathbf{%s}" % core if sig else core
    return r"$%s$\,{\scriptsize$[%s,%s]$}" % (core, f.format(ci[0]), f.format(ci[1]))


summary = {"auc": {}, "split": {}, "ranking": {}}
rows = []
for name, window, g in TASKS:
    n = {k: len(v) for k, v in g.items()}
    summary["auc"][name] = {"window": window, "n": n,
                            "mean": {k: float(np.mean(list(v.values()))) for k, v in g.items()}}
    cells = [name]
    for a, b in CONTRASTS:
        est, ci = boot_diff(list(g[a].values()), list(g[b].values()))
        summary["auc"][name][f"{a}-{b}"] = [float(est), [float(ci[0]), float(ci[1])]]
        if (a, b) != ("brier_aux", "ctrl"):
            cells.append(cell(est, ci))
    rows.append(cells)

lines = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
         r" & \multicolumn{1}{c}{MeanCE} & \multicolumn{1}{c}{CE-Trunk} & \multicolumn{1}{c}{CE-Trunk} & \multicolumn{1}{c}{Brier-aux} \\",
         r"Task & \multicolumn{1}{c}{$-$ Huber} & \multicolumn{1}{c}{$-$ Huber} & \multicolumn{1}{c}{$-$ Ctrl} & \multicolumn{1}{c}{$-$ CE-Trunk} \\",
         r"\midrule"]
lines += [" & ".join(r) + r" \\" for r in rows]
lines += [r"\bottomrule", r"\end{tabular}"]
(TAB / "trunk_tasks.tex").write_text("\n".join(lines) + "\n")

# ---- head/trunk 拆分跨任务 ----
split_rows = []
for name, stage, refs in (("Humanoid-Run", "appg-g1b-split-humanoid-run",
                           {m: csv_col(REP, m, "auc", range(5)) for m in ("mean_ce", "cat_brier")}),
                          ("H1-Slide", "appg-g1b-split-h1-slide", None)):
    if refs is None:
        # H1-Slide 的 5-seed 复现实验参照（与 analyze_online_tests.py 相同来源）
        H1REP = "outputs/cross_task_replication/rep_h15/runs.csv"
        refs = {m: csv_col(H1REP, m, "auc", range(5)) for m in ("mean_ce", "cat_brier")}
    bc = new(stage, "split_brier_head_ce_trunk", "auc_100k_500k")
    cb = new(stage, "split_ce_head_brier_trunk", "auc_100k_500k")
    tk = {k: sum(new_take(stage, v).values()) for k, v in (("bc", "split_brier_head_ce_trunk"),
                                                            ("cb", "split_ce_head_brier_trunk"))}
    d = {}
    for lab, a, b in (("bc-mean_ce", bc, refs["mean_ce"]), ("bc-brier", bc, refs["cat_brier"]),
                      ("cb-mean_ce", cb, refs["mean_ce"]), ("cb-brier", cb, refs["cat_brier"])):
        est, ci = boot_diff(list(a.values()), list(b.values()))
        d[lab] = [float(est), [float(ci[0]), float(ci[1])]]
    summary["split"][name] = {"mean": {"mean_ce": float(np.mean(list(refs["mean_ce"].values()))),
                                       "brier": float(np.mean(list(refs["cat_brier"].values()))),
                                       "brier_head_ce_trunk": float(np.mean(list(bc.values()))),
                                       "ce_head_brier_trunk": float(np.mean(list(cb.values())))},
                              "sd": {"brier_head_ce_trunk": float(np.std(list(bc.values()), ddof=1)),
                                     "ce_head_brier_trunk": float(np.std(list(cb.values()), ddof=1))},
                              "takeoff": tk, "diff": d}
lines = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
         r" & \multicolumn{2}{c}{Humanoid-Run} & \multicolumn{2}{c}{H1-Slide} \\",
         r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
         r"Head / trunk loss & AUC & vs.\ Brier & AUC & vs.\ Brier \\", r"\midrule"]
for lab, key, dk in (("CE / CE (MeanCE)", "mean_ce", None), ("Brier / Brier (Brier)", "brier", None),
                     ("Brier / CE", "brier_head_ce_trunk", "bc-brier"), ("CE / Brier", "ce_head_brier_trunk", "cb-brier")):
    c = [lab]
    for name in ("Humanoid-Run", "H1-Slide"):
        s = summary["split"][name]
        c.append(f"${s['mean'][key]:.1f}$")
        c.append(cell(*s["diff"][dk], digits=1) if dk else "")
    lines.append(" & ".join(c) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
(TAB / "split_tasks.tex").write_text("\n".join(lines) + "\n")

# ---- 动作排序 τ ----
AR = ROOT / "outputs/action_ranking"


def taus(d, env, m, seeds):
    out = []
    for s in seeds:
        f = AR / d / f"{env}_{m}_seed{s}_1000000.json"
        if f.exists():
            out.append(json.loads(f.read_text())["summary"]["tau"])
    return out


lines = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
         r"Task & Huber & MeanCE & CE-Trunk & Ctrl & Brier-aux & CE-Trunk $-$ Ctrl \\", r"\midrule"]
for name, env in (("H1-Walk", "h1hand-walk"), ("H1-Run", "h1hand-run"), ("H1-Slide", "h1hand-slide")):
    t = {"huber": taus("pilot", env, "huber", range(3)), "mean_ce": taus("pilot", env, "mean_ce", range(3)),
         "ce_trunk": taus("trunk_1m", env, "p1_ce_aux", range(5)), "ctrl": taus("trunk_1m", env, "p1_huber_aux", range(5)),
         "brier_aux": taus("trunk_1m", env, "p1_brier_aux", range(5))}
    est, ci = boot_diff(t["ce_trunk"], t["ctrl"])
    summary["ranking"][name] = {"mean": {k: float(np.mean(v)) for k, v in t.items()},
                                "n": {k: len(v) for k, v in t.items()},
                                "ce_trunk-ctrl": [float(est), [float(ci[0]), float(ci[1])]],
                                "mean_ce-huber": [float(x) if np.isscalar(x) else [float(y) for y in x]
                                                  for x in boot_diff(t["mean_ce"], t["huber"])],
                                "brier_aux-ce_trunk": [float(x) if np.isscalar(x) else [float(y) for y in x]
                                                       for x in boot_diff(t["brier_aux"], t["ce_trunk"])]}
    lines.append(" & ".join([name] + [f"${np.mean(t[k]):.3f}$" for k in ("huber", "mean_ce", "ce_trunk", "ctrl", "brier_aux")]
                            + [cell(est, ci, digits=3)]) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
(TAB / "ranking_trunk.tex").write_text("\n".join(lines) + "\n")

(ROOT / "outputs/trunk_split_summary.json").write_text(json.dumps(summary, indent=1))
print(json.dumps(summary, indent=1))

# ---- 附录：各组 AUC 均值 ± SD ----
lines = [r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
         r"Task & Huber & MeanCE & CE-Trunk & Ctrl & Brier-aux \\", r"\midrule"]
for name, window, g in TASKS:
    c = [name]
    for k in ("huber", "mean_ce", "ce_trunk", "ctrl", "brier_aux"):
        v = list(g[k].values())
        c.append(f"${np.mean(v):.1f}\\pm{np.std(v, ddof=1):.1f}$")
    lines.append(" & ".join(c) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
(TAB / "trunk_tasks_abs.tex").write_text("\n".join(lines) + "\n")
