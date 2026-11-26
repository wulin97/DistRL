#!/usr/bin/env python3
"""汇总多 seed 探针消融：先在 minibatch 顺序上平均，再跨 seed 报告均值、范围与方向一致的 seed 数。"""
import json
import sys
from pathlib import Path

import numpy as np

DIR = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs/fixed_data_probe/ablations_multiseed")
METHODS = ("cat_huber", "cat_brier", "mean_ce")
SHORT = {"cat_huber": "CatHub", "cat_brier": "Brier", "mean_ce": "CE"}


def load(init):
    out = {}
    for f in sorted(DIR.glob(f"seed*_{init}_init.json")):
        d = json.loads(f.read_text())
        out[d["seed"]] = d
    return out


def value(d, cond, method, update, mask, key):
    v = [x[mask][key] for r in d["runs"]
         if (r["optimizer"], r["lr"], r["subset"]) == cond and r["method"] == method
         for x in r["rows"] if x["update"] == update and x[mask][key] is not None]
    return float(np.mean(v)) if v else np.nan


def per_seed(runs, cond, method, update, mask, key):
    return np.array([value(d, cond, method, update, mask, key) for d in runs.values()])


def fmt(a):
    a = a[~np.isnan(a)]
    return f"{a.mean():6.3f} [{a.min():.3f},{a.max():.3f}]" if len(a) else "   -   "


def main():
    for init in ("cat_huber", "mean_ce"):
        runs = load(init)
        if not runs:
            continue
        d0 = next(iter(runs.values()))
        conds = sorted({(r["optimizer"], r["lr"], r["subset"]) for r in d0["runs"]}, key=str)
        sizes = {s: d["valid_mask_sizes"]["conflict"] for s, d in runs.items()}
        print(f"\n======== init={init}  seeds={list(runs)}  valid conflict n={sizes}")
        for mask in ("all", "conflict"):
            print(f"\n  [{mask}]  mean [min,max] over seeds")
            for cond in conds:
                for upd in (100, 400):
                    cells = []
                    for m in METHODS:
                        cells.append(f"{SHORT[m]} ovl {fmt(per_seed(runs, cond, m, upd, mask, 'overlap'))} "
                                     f"Q {fmt(per_seed(runs, cond, m, upd, mask, 'q_mae'))}")
                    print(f"  {cond[0]:4s} {cond[1]:<7g} {cond[2]:5s} @{upd:<3d} " + " | ".join(cells))
        # 关键成对对比：每个 seed 内的差值，报告方向一致的 seed 数
        print("\n  key paired contrasts (per-seed differences; #seeds with stated sign / #seeds)")

        def contrast(label, a, b, sign):
            diff = a - b
            ok = diff[~np.isnan(diff)]
            n = int((np.sign(ok) == sign).sum())
            print(f"   {label:72s} mean {ok.mean():+.3f}  {n}/{len(ok)}")

        adam = ("adam", 3e-4, "all")
        for upd in (100,):
            contrast("Adam all: Q err CE - CatHub @100 (all)  [>0 = Huber faster]",
                     per_seed(runs, adam, "mean_ce", upd, "all", "q_mae"),
                     per_seed(runs, adam, "cat_huber", upd, "all", "q_mae"), +1)
        for lr in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0):
            sgd = ("sgd", lr, "all")
            contrast(f"SGD {lr:g}: Q err CE - CatHub @400 (all)  [<0 = CE faster]",
                     per_seed(runs, sgd, "mean_ce", 400, "all", "q_mae"),
                     per_seed(runs, sgd, "cat_huber", 400, "all", "q_mae"), -1)
            contrast(f"SGD {lr:g}: Q err CE - Brier  @400 (all)  [<0 = CE faster]",
                     per_seed(runs, sgd, "mean_ce", 400, "all", "q_mae"),
                     per_seed(runs, sgd, "cat_brier", 400, "all", "q_mae"), -1)
        for sub in ("head", "trunk"):
            cond = ("adam", 3e-4, sub)
            for upd in (100, 400):
                contrast(f"Adam {sub}-only: overlap CE - Brier @{upd} (all)  [>0 = CE faster]",
                         per_seed(runs, cond, "mean_ce", upd, "all", "overlap"),
                         per_seed(runs, cond, "cat_brier", upd, "all", "overlap"), +1)
        for opt in (("adam", 3e-4, "all"), ("sgd", 0.03, "all"), ("sgd", 0.3, "all")):
            contrast(f"{opt[0]} {opt[1]:g}: conflict Q err CE - CatHub @400  [<0 = CE better]",
                     per_seed(runs, opt, "mean_ce", 400, "conflict", "q_mae"),
                     per_seed(runs, opt, "cat_huber", 400, "conflict", "q_mae"), -1)


if __name__ == "__main__":
    main()
