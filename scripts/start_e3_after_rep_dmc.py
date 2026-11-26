#!/usr/bin/env python3
"""DMC 跨任务复现完成后，在 GPU0 低并发恢复 E3 剩余 run。"""
from __future__ import annotations

import os
import sys

import json
from pathlib import Path
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(os.environ.get("PYTHON", sys.executable))
STATE = ROOT / "outputs/launcher_logs/factorial_rep_dmc5/state.json"


def main():
    while True:
        if STATE.is_file():
            state = json.loads(STATE.read_text())
            if state["failed"]:
                raise RuntimeError(f"DMC 复现失败，不自动恢复 E3：{state['failed']}")
            if len(state["completed"]) == state["total"] and not state["running"]:
                break
        time.sleep(30)
    print("DMC 复现完成，GPU0 单并发恢复 E3 未完成任务", flush=True)
    subprocess.run([str(PYTHON), "-u", "scripts/run_factorial_queue.py", "e3",
                    "--gpu", "0", "--max-parallel", "1"], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
