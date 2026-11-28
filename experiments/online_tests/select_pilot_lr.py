#!/usr/bin/env python3
"""按事先写定的规则为 G.1(a) 选择每种损失的 SGD 步长（PROTOCOL.md §2）。

规则：在 pilot seed 上，取 50k–500k AUC 最大的步长；并列取较小步长；AUC 为 nan（发散或缺失评估）视为失败；
若某损失全部失败，取最小步长并在 chosen_lr.json 中标记 all_failed。结果一旦写出不再覆盖（除非 --force）。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from curves import RES, summarize  # noqa: E402
from jobs import CHOSEN_LR_FILE, PILOT_LRS, SGD_VARIANTS, pilot_jobs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if CHOSEN_LR_FILE.exists() and not args.force:
        sys.exit(f"{CHOSEN_LR_FILE} 已存在；规则要求选定后不再修改（如确需重选请加 --force 并在 PROGRESS_LOG.md 记录原因）")
    data = summarize()
    missing = [j["id"] for j in pilot_jobs() if j["id"] not in data]
    if missing:
        sys.exit(f"pilot 未全部完成，缺少：{missing}")
    table, chosen, flags = {}, {}, {}
    for v in SGD_VARIANTS:
        table[v] = {}
        for lr in PILOT_LRS:
            jid = f"appg-g1a-pilot-lr{lr:g}__{v}__seed100"
            table[v][f"{lr:g}"] = data[jid]["auc_50k_500k"]
        valid = {float(k): a for k, a in table[v].items() if not math.isnan(a)}
        if valid:
            best = max(valid.values())
            chosen[v] = min(lr for lr, a in valid.items() if a == best)
        else:
            chosen[v] = min(PILOT_LRS); flags[v] = "all_failed"
    out = {"rule": "max pilot AUC 50k-500k; ties -> smaller lr; nan = failure", "pilot_auc": table,
           "chosen_lr": chosen, "flags": flags, "selected_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    CHOSEN_LR_FILE.write_text(json.dumps(out, indent=2))
    (RES / "chosen_lr.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
