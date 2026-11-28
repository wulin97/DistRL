#!/usr/bin/env python3
"""按 PROTOCOL.md 事先写定的规则判定 SAC 试跑：继续 / 放弃，以及阶段 1 的支撑。写 STAGE_DECISION.json。

  python experiments/sac_backbone/decide_stage.py      # 需在试跑 18 个 run 全部完成后运行；结果一旦写出不再覆盖（除非 --force）
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "experiments/online_tests"))
from curves import RES, summarize  # noqa: E402

sys.path.insert(0, str(HERE))
from jobs import sac_pilot_jobs  # noqa: E402

OUT = HERE / "STAGE_DECISION.json"
TAGS = ("support/soft_target_below", "support/soft_target_above",
        "support/c51_atoms_below_strict", "support/c51_atoms_above_strict")


def run_dir(name):
    d = ROOT / "outputs" / "runs" / name
    return d


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--force", action="store_true"); args = ap.parse_args()
    if OUT.exists() and not args.force:
        sys.exit(f"{OUT} 已存在；规则要求判定后不再修改（如确需重判请加 --force 并在 PROGRESS_LOG.md 记录原因）")
    data = summarize()
    jobs = sac_pilot_jobs()
    missing = [j["id"] for j in jobs if j["id"] not in data]
    if missing:
        sys.exit(f"试跑未全部完成，缺少：{missing}")
    report, go_tasks, max_oob, soft_range, trigger, bonus = {}, [], 0.0, [], {}, []
    for j in jobs:
        rec = data[j["id"]]
        curve = {int(k): v for k, v in rec["curve"].items()}
        final = curve[max(curve)]
        acc = EventAccumulator(str(run_dir(rec["run_dir"])), size_guidance={"scalars": 0}); acc.Reload()
        tags = acc.Tags()["scalars"]
        start = min(50_000, max(curve) // 2)   # 正式 run 为 50k；缩短的演练按半程
        oob = {t: max([e.value for e in acc.Scalars(t) if e.step > start], default=0.0) for t in TAGS if t in tags}
        max_oob = max([max_oob, *oob.values()])
        for t, v in oob.items():
            if v > 0.01:
                trigger.setdefault(t, []).append(j["id"])
        lo = [e.value for e in acc.Scalars("target/soft_min") if e.step > start]
        hi = [e.value for e in acc.Scalars("target/soft_max") if e.step > start]
        if lo and hi:
            soft_range.append((min(lo), max(hi)))
        b = [e.value for e in acc.Scalars("sac/entropy_bonus_mean") if e.step > start]
        if b:
            bonus.append((min(b), max(b)))
        report[j["id"]] = {"final_return": final, "max_out_of_support_after_50k": oob}
    for stage in sorted({j["stage"] for j in jobs}):
        for v in ("huber", "mean_ce", "c51"):
            finals = [report[j["id"]]["final_return"] for j in jobs if j["stage"] == stage and j["variant"] == v]
            if sum(f > 200 for f in finals) >= 2:
                go_tasks.append(f"{stage}:{v}")
    decision = "go" if go_tasks else "stop"
    support = [-10.0, 40.0]
    support_rule_triggered = max_oob > 0.01
    if support_rule_triggered:
        # soft 回报界：Q ≤ r_max/(1−γ) + B_max/(1−γ^n)，Q ≥ r_min/(1−γ) + B_min/(1−γ^n)（熵项只在每段 n 步的 bootstrap 处加入）
        gamma, n = 0.975, 3
        k = 1.0 / (1.0 - gamma ** n)
        b_lo = min(q[0] for q in bonus) if bonus else 0.0
        b_hi = max(q[1] for q in bonus) if bonus else 0.0
        lo = min(min(q[0] for q in soft_range), min(0.0, b_lo) * k)
        hi = max(max(q[1] for q in soft_range), 40.0 + max(0.0, b_hi) * k)
        # 只扩展、不收缩：取默认支撑与试跑分位数范围的并集
        support = [min(-10.0, math.floor(lo / 10) * 10), max(40.0, math.ceil(hi / 10) * 10)]
    out = {"rule": "go if any task has any variant with final return > 200 in >=2/3 seeds; "
                   "support rule: max strict out-of-support fraction after 50k > 1% -> union of [-10, 40], the soft-target range "
                   "logged after 50k, and the soft-return bound 40 + B_max/(1-gamma^n) / B_min/(1-gamma^n) from the logged "
                   "entropy bonus; rounded outward to multiples of 10 (K=51; expand only)",
           "decision": decision, "qualifying": go_tasks, "max_out_of_support_after_50k": max_oob,
           "support_rule_triggered": support_rule_triggered, "triggered_by": trigger,
           "soft_target_range_after_start": [min(q[0] for q in soft_range), max(q[1] for q in soft_range)],
           "entropy_bonus_range_after_start": [min(q[0] for q in bonus), max(q[1] for q in bonus)] if bonus else None,
           "stage1_support": support,
           "per_run": report, "decided_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    OUT.write_text(json.dumps(out, indent=2))
    (RES / "sac_stage_decision.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("decision", "qualifying", "max_out_of_support_after_50k",
                                          "support_rule_triggered", "stage1_support")}, indent=2))


if __name__ == "__main__":
    main()
