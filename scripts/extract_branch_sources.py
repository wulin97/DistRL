#!/usr/bin/env python3
"""分支实验起点 run 的原始评估曲线（检查点之前的共同部分），供 fig_loss (d–h) 使用。
需要 tensorboard 和 Humanoid-Walk loss_controls 的日志。输出 outputs/theory_probe/branch_source_curves.json"""
import glob, json, sys
from pathlib import Path
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
ROOT = Path(__file__).resolve().parents[1]
SRC = [("mean_ce", s, "factorial-e1-humanoid-walk-500k") for s in (4, 6, 8)] + [("cat_brier", s, "factorial-e1-brier-humanoid-walk-500k") for s in (0, 1, 7)]
out = {}
for m, s, stage in SRC:
    ds = glob.glob(str(ROOT / f"outputs/runs/{stage}__*__{m}__seed{s}__*")); assert len(ds) == 1, ds
    ea = EventAccumulator(ds[0], size_guidance={"scalars": 0}); ea.Reload()
    tags = ea.Tags()["scalars"]
    tag = [t for t in tags if "eval" in t.lower() and "return" in t.lower()]
    if len(sys.argv) > 1: print(tags)
    out[f"{m}_s{s}"] = {"run": Path(ds[0]).name, "tag": tag[0], "curve": {e.step: e.value for e in ea.Scalars(tag[0])}}
    print(m, s, tag, [(e.step, round(e.value, 1)) for e in ea.Scalars(tag[0])][:42])
(ROOT / "outputs/theory_probe/branch_source_curves.json").write_text(json.dumps(out, indent=1))
