#!/usr/bin/env python3
"""等待后台队列完成后自动汇总；失败时停止，不伪造完整结果。"""
from __future__ import annotations

import os
import sys

import argparse
import json
from pathlib import Path
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(os.environ.get("PYTHON", sys.executable))
PHASES = {
    "e0": (ROOT / "outputs/launcher_logs/e0_dmc_final_eval/state.json",
           ROOT / "scripts/summarize_robust_final.py"),
    "e1": (ROOT / "outputs/launcher_logs/factorial_e1/state.json",
           ROOT / "scripts/summarize_e1_takeoff.py"),
    "e1_brier": (ROOT / "outputs/launcher_logs/factorial_e1_brier/state.json",
                 ROOT / "scripts/summarize_e1_brier.py"),
    "p_paths": (ROOT / "outputs/launcher_logs/factorial_p_paths/state.json",
                ROOT / "scripts/summarize_gradient_paths.py"),
    "rep_dmc": (ROOT / "outputs/launcher_logs/factorial_rep_dmc/state.json",
                ROOT / "scripts/summarize_cross_task.py"),
    "rep_h1": (ROOT / "outputs/launcher_logs/factorial_rep_h1/state.json",
               ROOT / "scripts/summarize_cross_task.py"),
    "rep_dmc5": (ROOT / "outputs/launcher_logs/factorial_rep_dmc5/state.json",
                 ROOT / "scripts/summarize_cross_task.py"),
    "rep_h15": (ROOT / "outputs/launcher_logs/factorial_rep_h15/state.json",
                ROOT / "scripts/summarize_cross_task.py"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=PHASES)
    args = parser.parse_args()
    state_path, summary_script = PHASES[args.phase]
    while True:
        if state_path.is_file():
            state = json.loads(state_path.read_text())
            if state["failed"]:
                raise RuntimeError(f"{args.phase} queue has failed jobs: {state['failed']}")
            if len(state["completed"]) == state["total"]:
                break
        time.sleep(30)
    print(f"{args.phase} 完成，开始汇总", flush=True)
    command = [str(PYTHON), "-u", str(summary_script)]
    if args.phase in {"rep_dmc", "rep_h1", "rep_dmc5", "rep_h15"}:
        command += ["--phase", args.phase]
    subprocess.run(command, cwd=ROOT, check=True)
    print(f"{args.phase} 汇总完成", flush=True)


if __name__ == "__main__":
    main()
