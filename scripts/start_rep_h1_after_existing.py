#!/usr/bin/env python3
"""等待 P 路径与旧 H1 补跑都完成，再在 GPU1 启动 H1-Slide 复现队列。"""
from __future__ import annotations

import os
import sys

import json
from pathlib import Path
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(os.environ.get("PYTHON", sys.executable))
PREREQUISITES = (
    ROOT / "outputs/launcher_logs/factorial_p_paths/state.json",
    ROOT / "outputs/launcher_logs/factorial_e1_h1/state.json",
)


def main():
    while True:
        ready = True
        for state_path in PREREQUISITES:
            if not state_path.is_file():
                ready = False
                continue
            state = json.loads(state_path.read_text())
            if state["failed"]:
                raise RuntimeError(f"前置队列失败，不自动启动 H1 复现：{state_path}: {state['failed']}")
            ready &= len(state["completed"]) == state["total"] and not state["running"]
        if ready:
            break
        time.sleep(30)
    print("P 路径与旧 H1 补跑均已完成，启动 H1-Slide 五种子未完成任务", flush=True)
    subprocess.run([str(PYTHON), "-u", "scripts/run_factorial_queue.py", "rep_h15",
                    "--gpu", "1", "--max-parallel", "1"], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
