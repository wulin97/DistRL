#!/usr/bin/env python3
"""E2 训练完成后，自动对 6 个 HL-Gauss 模型做 30-reset 确定性复评。"""
from __future__ import annotations

import os
import sys

import json
from pathlib import Path
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(os.environ.get("PYTHON", sys.executable))
STATE = ROOT / "outputs/launcher_logs/factorial_e2/state.json"
OUT = ROOT / "outputs/robust_final_eval/e2"


def main():
    while True:
        if STATE.is_file():
            state = json.loads(STATE.read_text())
            if state["failed"]:
                raise RuntimeError(f"E2 training had failed jobs: {state['failed']}")
            if len(state["completed"]) == state["total"]:
                break
        time.sleep(30)
    for env_id in ("dm_control/humanoid-run-v0", "dm_control/dog-run-v0"):
        for seed in range(3):
            path = OUT / env_id.replace("/", "_") / f"hl_gauss__seed{seed}" / "summary.json"
            if path.is_file():
                continue
            print(f"复评 {env_id} HL-Gauss seed{seed}", flush=True)
            subprocess.run([str(PYTHON), "-u", "scripts/evaluate_dmc_final.py", "--env-id", env_id,
                            "--method", "hl_gauss", "--seed", str(seed)], cwd=ROOT, check=True)
    print("E2 HL-Gauss 6/6 最终复评完成", flush=True)
    subprocess.run([str(PYTHON), "-u", "scripts/summarize_e2.py"], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
