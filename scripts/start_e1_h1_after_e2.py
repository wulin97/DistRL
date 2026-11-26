#!/usr/bin/env python3
"""E2 完成后在 GPU1 启动 H1-Run/Slide 的 Cat-Huber 六条验证。"""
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


def main():
    while True:
        if STATE.is_file():
            state = json.loads(STATE.read_text())
            if state["failed"]:
                raise RuntimeError(f"E2 failed; do not auto-start H1: {state['failed']}")
            if len(state["completed"]) == state["total"]:
                break
        time.sleep(30)
    print("E2 训练完成，启动 H1 Cat-Huber 六条验证", flush=True)
    subprocess.run([str(PYTHON), "-u", "scripts/run_factorial_queue.py", "e1_h1",
                    "--gpu", "1", "--max-parallel", "2"], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
