#!/usr/bin/env python3
"""从头训练的评估曲线（≤500k），run 列表与早期 AUC 表完全相同，供 fig_loss (a–c) 使用。
需要 tensorboard 和对应任务的日志。输出 outputs/theory_probe/scratch_curves.json"""
import csv, json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
ROOT = Path(__file__).resolve().parents[1]
SRC = {"humanoid-walk": "outputs/factorial_e1_brier/takeoff_runs.csv",
       "humanoid-run": "outputs/cross_task_replication/rep_dmc5/runs.csv",
       "h1-slide": "outputs/cross_task_replication/rep_h15/runs.csv"}


def read(job):
    task, m, seed, d = job
    ea = EventAccumulator(d, size_guidance={"scalars": 0}); ea.Reload()
    return dict(task=task, method=m, seed=int(seed), run=Path(d).name,
                curve={e.step: e.value for e in ea.Scalars("eval/mean_return") if e.step <= 500_000})


if __name__ == "__main__":
    jobs = [(t, r["method"], r["seed"], r["run_dir"]) for t, f in SRC.items() for r in csv.DictReader(open(ROOT / f))
            if r["method"] in ("huber", "cat_brier", "mean_ce")]
    with ProcessPoolExecutor(4) as ex:
        out = list(ex.map(read, jobs))
    (ROOT / "outputs/theory_probe/scratch_curves.json").write_text(json.dumps(out, indent=1))
    from collections import Counter
    for k, n in sorted(Counter((r["task"], r["method"], tuple(r["curve"])) for r in out).items()): print(k[0], k[1], n, k[2])
