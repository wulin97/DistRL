#!/usr/bin/env python3
"""学习率公平性：合并原网格与扩展网格，每种损失在每个实例上取最优学习率后再比较。

SGD 网格 {0.01,0.03,0.1,0.3,1,3,10,30}；Adam 网格 {1e-4,3e-4,1e-3,3e-3,1e-2}。
排除初始误差 <0.5 bin 的平凡实例（Humanoid-Walk s3）。发散（nan/inf）视为该学习率失败。
"""
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

BASE = Path("outputs/fixed_data_probe/rule_based")
M = ("cat_huber", "cat_brier", "mean_ce")
SGD = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
ADAM = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2)
UPDATES = (100, 400)


def q(runs, opt, lr, m, u):
    x = [row["all"]["q_mae"] for r in runs if r["optimizer"] == opt and abs(r["lr"] - lr) < 1e-12
         and r["subset"] == "all" and r["method"] == m for row in r["rows"] if row["update"] == u]
    x = [v for v in x if v is not None and np.isfinite(v)]
    return float(np.mean(x)) if len(x) == 2 else np.inf  # 两个顺序都有限才算有效


def main():
    out = defaultdict(list)
    for f in sorted((BASE / "ablation").glob("*.json")):
        d = json.loads(f.read_text())
        ext = BASE / "lr_extension" / f.name
        runs = d["runs"] + (json.loads(ext.read_text())["runs"] if ext.exists() else [])
        task = d["env"].split("/")[-1].replace("-v0", "")
        q0 = q(runs, "adam", 3e-4, "mean_ce", 0)
        if q0 < .5:
            continue
        rec = {"name": f"{task} s{d['seed']} {d['initial_method']}"}
        for opt, grid in (("sgd", SGD), ("adam", ADAM)):
            for m in M:
                for u in UPDATES:
                    vals = {lr: q(runs, opt, lr, m, u) for lr in grid}
                    best = min(vals, key=vals.get)
                    rec[(opt, m, u)] = (vals[best], best)
        out[task].append(rec)
    for task, recs in out.items():
        print(f"\n== {task}  n={len(recs)}  (误差比 = 对手/CE，各自取最优学习率；>1 表示 CE 更好)")
        for u in UPDATES:
            for opt in ("sgd", "adam"):
                for other in ("cat_huber", "cat_brier"):
                    r = np.array([x[(opt, other, u)][0] / x[(opt, "mean_ce", u)][0] for x in recs])
                    print(f"   @{u:<3d} {opt:4s} {other:9s}/CE  geo-mean {np.exp(np.log(r).mean()):5.2f}  "
                          f"median {np.median(r):5.2f}  CE better {(r > 1).sum()}/{len(r)}")
        for opt, grid in (("sgd", SGD), ("adam", ADAM)):
            for m in M:
                c = Counter(x[(opt, m, 400)][1] for x in recs)
                edge = sum(v for k, v in c.items() if k in (grid[0], grid[-1]))
                print(f"   best {opt} lr @400 {m:9s}: {dict(sorted(c.items()))}  at grid edge {edge}/{len(recs)}")
        for m in M:
            r = np.array([x[("sgd", m, 400)][0] / x[("adam", m, 400)][0] for x in recs])
            print(f"   {m:9s} best-SGD / best-Adam Q err @400: geo-mean {np.exp(np.log(r).mean()):5.2f}")


if __name__ == "__main__":
    main()
