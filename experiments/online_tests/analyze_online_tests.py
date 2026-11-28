#!/usr/bin/env python3
"""本地分析：读取服务器带回的附录 G 结果包，与本地 E1 参照组（Adam、c=1、seeds 0–4）对比，按 PROTOCOL.md 输出报告。

  python experiments/online_tests/analyze_online_tests.py <结果包.tar.gz 或已解压目录> [--out docs/ONLINE_TESTS_RESULTS.md]

参照组 AUC 来自 outputs/factorial_e1_brier/takeoff_runs.csv 与 outputs/gradient_paths/takeoff_runs.csv，
口径与服务器上的 curves.py 相同（50k–500k 梯形积分 / 450k）。区间为两组 seed 独立重采样的 bootstrap 95% 区间。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import tarfile
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SEEDS = range(5)
NAMES = {"mean_ce": "MeanCE", "cat_brier": "Brier", "cat_huber": "Cat-Huber", "huber": "Huber",
         "split_brier_head_ce_trunk": "Brier-Head/CE-Trunk", "split_ce_head_brier_trunk": "CE-Head/Brier-Trunk"}


def reference():
    ref = {}
    for f in ("outputs/factorial_e1_brier/takeoff_runs.csv", "outputs/gradient_paths/takeoff_runs.csv"):
        for r in csv.DictReader(open(ROOT / f)):
            if int(r["seed"]) in SEEDS:
                ref.setdefault(r["method"], {})[int(r["seed"])] = (float(r["auc_50k_500k"]), int(r["success_gt_200"]))
    return ref


def load_results(path: Path) -> dict:
    if path.is_file():
        tmp = Path(tempfile.mkdtemp())
        with tarfile.open(path) as t:
            t.extractall(tmp)
        path = tmp
    return json.loads((path / "appg_results" / "curves.json").read_text())


def group(curves, stage, variant):
    out = {}
    for rec in curves.values():
        j = rec["job"]
        if j["stage"] == stage and j["variant"] == variant:
            out[j["seed"]] = (rec["auc_50k_500k"], int(bool(rec["takeoff_200"])))
    return out


def boot_diff(a, b, n=10_000, seed=20261114):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) == 0 or len(b) == 0 or np.isnan(a).any() or np.isnan(b).any():
        return math.nan, (math.nan, math.nan)
    rng = np.random.default_rng(seed)
    d = rng.choice(a, (n, len(a))).mean(1) - rng.choice(b, (n, len(b))).mean(1)
    return a.mean() - b.mean(), tuple(np.percentile(d, [2.5, 97.5]))


def fmt(est, ci):
    return "n/a" if math.isnan(est) else f"{est:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]"


def summary_row(label, g):
    aucs = [v[0] for v in g.values()]
    take = sum(v[1] for v in g.values())
    m = np.mean(aucs) if aucs else math.nan
    s = np.std(aucs, ddof=1) if len(aucs) > 1 else math.nan
    return f"| {label} | {len(g)} | {m:.2f} ± {s:.2f} | {take}/{len(g)} |"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "ONLINE_TESTS_RESULTS.md")
    args = ap.parse_args()
    curves, ref = load_results(args.results), reference()
    vals = lambda g: [v[0] for v in g.values()]
    L = ["# 附录 G 结果（由 analyze_online_tests.py 生成）", "",
         f"结果来源：`{args.results}`；参照组：本地 E1（Adam，c=1，seeds 0–4）。AUC = 50k–500k 归一化 AUC。", ""]

    # pilot
    L += ["## G.1(a) pilot（seed 100 上各步长的 AUC）", ""]
    L += ["| 方法 | " + " | ".join(f"lr {lr}" for lr in ("0.03", "0.1", "0.3", "1")) + " |", "|---|---|---|---|---|"]
    for v in ("mean_ce", "cat_brier", "cat_huber"):
        cells = []
        for lr in ("0.03", "0.1", "0.3", "1"):
            g = group(curves, f"appg-g1a-pilot-lr{lr}", v)
            cells.append(f"{g[100][0]:.1f}" if 100 in g and not math.isnan(g[100][0]) else "n/a")
        L.append(f"| {NAMES[v]} | " + " | ".join(cells) + " |")

    # G.1(a)
    L += ["", "## G.1(a) SGD critic vs Adam 参照", "", "| 组 | n | AUC mean ± SD | takeoff >200 |", "|---|---|---|---|"]
    sgd = {v: group(curves, "appg-g1a-sgd", v) for v in ("mean_ce", "cat_brier", "cat_huber")}
    for v, g in sgd.items():
        L.append(summary_row(f"{NAMES[v]} (SGD)", g))
        L.append(summary_row(f"{NAMES[v]} (Adam, E1)", ref.get(v, {})))
    L += ["", "**预测**：SGD 下 MeanCE 的优势 ≥ Adam 下的优势。", "", "| 对比 | SGD | Adam (E1) |", "|---|---|---|"]
    for other in ("cat_brier", "cat_huber"):
        L.append(f"| MeanCE − {NAMES[other]} | {fmt(*boot_diff(vals(sgd['mean_ce']), vals(sgd[other])))} | "
                 f"{fmt(*boot_diff(vals(ref.get('mean_ce', {})), vals(ref.get(other, {}))))} |")

    # G.1(b)
    L += ["", "## G.1(b) head / trunk 拆分（Adam）", "", "| 组 | n | AUC mean ± SD | takeoff >200 |", "|---|---|---|---|"]
    split = {v: group(curves, "appg-g1b-split", v) for v in ("split_brier_head_ce_trunk", "split_ce_head_brier_trunk")}
    for v, g in split.items():
        L.append(summary_row(NAMES[v], g))
    for v in ("mean_ce", "cat_brier"):
        L.append(summary_row(f"{NAMES[v]} (E1)", ref.get(v, {})))
    L += ["", "**预测**：Brier-Head/CE-Trunk ≈ MeanCE；CE-Head/Brier-Trunk ≈ Brier。", "", "| 对比 | 差值 [95% CI] |", "|---|---|"]
    for v in split:
        for r in ("mean_ce", "cat_brier"):
            L.append(f"| {NAMES[v]} − {NAMES[r]} | {fmt(*boot_diff(vals(split[v]), vals(ref.get(r, {}))))} |")

    # G.1(b) 跨任务补充（若结果包中存在）
    xtasks = {"humanoid-run": "outputs/cross_task_replication/rep_dmc5/runs.csv",
              "h1-slide": "outputs/cross_task_replication/rep_h15/runs.csv"}
    if any(r["job"]["stage"].startswith("appg-g1b-split-") for r in curves.values()):
        L += ["", "## G.1(b) 跨任务（Adam；AUC = 100k–500k，与论文复现实验口径一致）", ""]
        for tag, ref_csv in xtasks.items():
            refx = {}
            for r in csv.DictReader(open(ROOT / ref_csv)):
                if int(r["seed"]) in SEEDS:
                    refx.setdefault(r["method"], {})[int(r["seed"])] = (float(r["auc"]), int(r["success_gt_200"]))
            gx = {}
            for v in ("split_brier_head_ce_trunk", "split_ce_head_brier_trunk"):
                gx[v] = {rec["job"]["seed"]: (rec["auc_100k_500k"], int(bool(rec["takeoff_200"])))
                         for rec in curves.values() if rec["job"]["stage"] == f"appg-g1b-split-{tag}" and rec["job"]["variant"] == v}
            L += [f"### {tag}", "", "| 组 | n | AUC mean ± SD | takeoff >200 |", "|---|---|---|---|"]
            for v, g in gx.items():
                L.append(summary_row(NAMES[v], g))
            for v in ("mean_ce", "cat_brier", "cat_huber", "huber"):
                if v in refx:
                    L.append(summary_row(f"{NAMES[v]} (复现实验)", refx[v]))
            L += ["", "| 对比 | 差值 [95% CI] |", "|---|---|"]
            for v in gx:
                for r in ("mean_ce", "cat_brier"):
                    L.append(f"| {NAMES[v]} − {NAMES[r]} | {fmt(*boot_diff(vals(gx[v]), vals(refx.get(r, {}))))} |")
            L.append("")

    # x_trunk：CE-Trunk / CE-Trunk-Ctrl 在 H1 任务上，1M 预算，AUC = 100k–1M（100k 网格）
    if any(r["job"]["stage"].startswith("appg-x-trunk-1m-") for r in curves.values()):
        cache = json.loads((ROOT / "paper/learning_curve_data.json").read_text())
        grid = list(range(100_000, 1_000_001, 100_000))
        auc1m = lambda c: sum((c[str(a)] + c[str(b)]) * (b - a) / 2 for a, b in zip(grid[:-1], grid[1:])) / (grid[-1] - grid[0])
        L += ["", "## x_trunk：CE-Trunk 在 HumanoidBench 上（Adam，1M；AUC = 100k–1M）", "",
              "参照组：主矩阵 Huber / MeanCE 的 2M runs 的前 1M（seeds 0–2，每 100k 评估一次）。", ""]
        names = {"p1_ce_aux": "CE-Trunk", "p1_huber_aux": "CE-Trunk-Ctrl"}
        for tag, env in (("h1-run", "h1hand-run-v0"), ("h1-walk", "h1hand-walk-v0"), ("h1-slide", "h1hand-slide-v0")):
            g = {v: {rec["job"]["seed"]: (rec["auc_100k_1m"], int(rec["curve"].get("1000000", 0) > 200))
                     for rec in curves.values() if rec["job"]["stage"] == f"appg-x-trunk-1m-{tag}" and rec["job"]["variant"] == v}
                 for v in names}
            ref = {m: {r["seed"]: (auc1m(r["curve"]), int(r["curve"]["1000000"] > 200)) for r in cache[env][m]}
                   for m in ("huber", "mean_ce")}
            L += [f"### {tag}", "", "| 组 | n | AUC mean ± SD | 1M 时回报 >200 |", "|---|---|---|---|"]
            for v, gv in g.items():
                L.append(summary_row(names[v], gv))
            for m in ("huber", "mean_ce"):
                L.append(summary_row(f"{NAMES[m]} (主矩阵)", ref[m]))
            L += ["", "| 对比 | 差值 [95% CI] |", "|---|---|",
                  f"| MeanCE − Huber（待解释的 CE 优势） | {fmt(*boot_diff(vals(ref['mean_ce']), vals(ref['huber'])))} |",
                  f"| CE-Trunk − Huber | {fmt(*boot_diff(vals(g['p1_ce_aux']), vals(ref['huber'])))} |",
                  f"| CE-Trunk − CE-Trunk-Ctrl | {fmt(*boot_diff(vals(g['p1_ce_aux']), vals(g['p1_huber_aux'])))} |",
                  f"| CE-Trunk-Ctrl − Huber | {fmt(*boot_diff(vals(g['p1_huber_aux']), vals(ref['huber'])))} |",
                  f"| MeanCE − CE-Trunk | {fmt(*boot_diff(vals(ref['mean_ce']), vals(g['p1_ce_aux'])))} |", ""]

    # x_auxbrier：辅助 Brier 头 vs CE-Trunk / CE-Trunk-Ctrl / Huber（预测排序：Ctrl ≤ Brier-aux ≤ CE-Trunk）
    if any(r["job"]["stage"].startswith("appg-x-auxbrier-") for r in curves.values()):
        L += ["", "## x_auxbrier：辅助 Brier 头（预测排序 CE-Trunk-Ctrl ≤ Brier-aux ≤ CE-Trunk）", ""]
        def new(stage, variant, key):
            return {rec["job"]["seed"]: (rec[key], int(bool(rec["takeoff_200"])))
                    for rec in curves.values() if rec["job"]["stage"] == stage and rec["job"]["variant"] == variant}
        def csv_ref(path, method, key, seeds):
            return {int(r["seed"]): (float(r[key]), int(r["success_gt_200"])) for r in csv.DictReader(open(ROOT / path))
                    if r["method"] == method and int(r["seed"]) in seeds}
        blocks = [("Humanoid-Walk（50k–500k，10 seeds）",
                   {"Brier-aux": new("appg-x-auxbrier-humanoid-walk", "p1_brier_aux", "auc_50k_500k"),
                    "CE-Trunk": csv_ref("outputs/gradient_paths/takeoff_runs.csv", "p1_ce_aux", "auc_50k_500k", range(10)),
                    "CE-Trunk-Ctrl": csv_ref("outputs/gradient_paths/takeoff_runs.csv", "p1_huber_aux", "auc_50k_500k", range(10)),
                    "Huber": csv_ref("outputs/gradient_paths/takeoff_runs.csv", "huber", "auc_50k_500k", range(10))}),
                  ("Humanoid-Run（100k–500k，5 seeds）",
                   {"Brier-aux": new("appg-x-auxbrier-humanoid-run", "p1_brier_aux", "auc_100k_500k"),
                    "CE-Trunk": csv_ref("outputs/cross_task_replication/rep_dmc5/runs.csv", "p1_ce_aux", "auc", SEEDS),
                    "CE-Trunk-Ctrl": new("appg-x-trunkctrl-humanoid-run", "p1_huber_aux", "auc_100k_500k"),
                    "Huber": csv_ref("outputs/cross_task_replication/rep_dmc5/runs.csv", "huber", "auc", SEEDS)})]
        cache = json.loads((ROOT / "paper/learning_curve_data.json").read_text())
        grid = list(range(100_000, 1_000_001, 100_000))
        auc1m = lambda c: sum((c[str(a)] + c[str(b)]) * (b - a) / 2 for a, b in zip(grid[:-1], grid[1:])) / (grid[-1] - grid[0])
        for tag, env in (("h1-run", "h1hand-run-v0"), ("h1-walk", "h1hand-walk-v0"), ("h1-slide", "h1hand-slide-v0")):
            blocks.append((f"{tag}（100k–1M）",
                           {"Brier-aux": new(f"appg-x-auxbrier-1m-{tag}", "p1_brier_aux", "auc_100k_1m"),
                            "CE-Trunk": new(f"appg-x-trunk-1m-{tag}", "p1_ce_aux", "auc_100k_1m"),
                            "CE-Trunk-Ctrl": new(f"appg-x-trunk-1m-{tag}", "p1_huber_aux", "auc_100k_1m"),
                            "Huber": {r["seed"]: (auc1m(r["curve"]), 0) for r in cache[env]["huber"]}}))
        for title, g in blocks:
            L += [f"### {title}", "", "| 组 | n | AUC mean ± SD | takeoff |", "|---|---|---|---|"]
            for k, v in g.items():
                L.append(summary_row(k, v))
            L += ["", "| 对比 | 差值 [95% CI] |", "|---|---|"]
            for a_, b_ in (("Brier-aux", "CE-Trunk"), ("Brier-aux", "CE-Trunk-Ctrl"), ("Brier-aux", "Huber")):
                if a_ in g and b_ in g and g[b_]:
                    L.append(f"| {a_} − {b_} | {fmt(*boot_diff(vals(g[a_]), vals(g[b_])))} |")
            L.append("")

    # G.2
    L += ["", "## G.2 reward × support 联合缩放（Adam）", "", "| 方法 | c=0.1 | c=1 (E1) | c=10 |", "|---|---|---|---|"]
    for v in ("huber", "cat_huber", "cat_brier", "mean_ce"):
        cells = []
        for tag in ("c0p1", None, "c10"):
            g = ref.get(v, {}) if tag is None else group(curves, f"appg-g2-scale-{tag}", v)
            a = vals(g)
            cells.append(f"{np.mean(a):.1f} ({len(a)})" if a else "n/a")
        L.append(f"| {NAMES[v]} | " + " | ".join(cells) + " |")
    L += ["", "**预测**：MeanCE、Brier 对 c 近似不变；Huber、Cat-Huber 随 c 改变。", "", "| 方法 | (c=0.1) − (c=1) | (c=10) − (c=1) |", "|---|---|---|"]
    for v in ("huber", "cat_huber", "cat_brier", "mean_ce"):
        base = vals(ref.get(v, {}))
        L.append(f"| {NAMES[v]} | {fmt(*boot_diff(vals(group(curves, 'appg-g2-scale-c0p1', v)), base))} | "
                 f"{fmt(*boot_diff(vals(group(curves, 'appg-g2-scale-c10', v)), base))} |")
    args.out.write_text("\n".join(L) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
