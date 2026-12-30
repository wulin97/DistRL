#!/usr/bin/env python3
"""第 3 节的阶梯：加入 Cat-Huber 后的 IQM 与相邻两级的 PoI。统计函数与 summarize_robust_final.py 相同。
输出 outputs/robust_final_eval/ladder_summary.json；原有四个方法的数值仍以 summary.json 为准。"""
import json
import numpy as np
import summarize_robust_final as R

M = ("mse", "huber", "cat_huber", "mean_ce", "c51")
R.METHODS = M
tasks, raw = R.load_scores()
S = {m: v / 1000 for m, v in raw.items()}
rng = np.random.default_rng(20261028)
old = json.loads((R.ROOT / "outputs/robust_final_eval/summary.json").read_text())["aggregate"]
out = {}
for name, idx in (("all12", range(12)), ("dmc6", range(6)), ("h1_6", range(6, 12))):
    a = {m: v[:, list(idx)] for m, v in S.items()}
    q = {m: dict(old[name]["iqm"][m]) for m in M if m != "cat_huber"}
    for m in q: assert abs(q[m]["estimate"] - R.iqm(a[m])) < 1e-9, m
    q["cat_huber"] = {"estimate": R.iqm(a["cat_huber"]), "ci95": R.bootstrap_iqm(a["cat_huber"], 10_000, rng)}
    p = {"c51_over_mean_ce": old[name]["probability_of_improvement"]["c51_over_mean_ce"]}
    for x, y in (("cat_huber", "huber"), ("mean_ce", "cat_huber")):
        p[f"{x}_over_{y}"] = {"estimate": R.poi(a[x], a[y]), "ci95": R.bootstrap_poi(a[x], a[y], 10_000, rng)}
    diff = {}
    for x, y in (("cat_huber", "huber"), ("mean_ce", "cat_huber")):
        b = []
        for _ in range(10_000):
            f = lambda v: R.iqm(np.take_along_axis(v, rng.integers(0, 3, size=v.shape), axis=0))
            b.append(f(a[x]) - f(a[y]))
        diff[f"{x}-{y}"] = {"estimate": R.iqm(a[x]) - R.iqm(a[y]), "ci95": np.quantile(b, [.025, .975]).tolist(),
                            "tasks_higher": int((a[x].mean(0) > a[y].mean(0)).sum())}
    out[name] = {"iqm": q, "probability_of_improvement": p, "iqm_difference": diff}
(R.ROOT / "outputs/robust_final_eval/ladder_summary.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=1))
