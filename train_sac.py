#!/usr/bin/env python3
"""SAC backbone entry point（critic 变体与 TD3 实验相同：mse / huber / cat_huber / cat_brier / mean_ce / c51）。"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import tyro

from return_decomp.sac import SACConfig, train_sac


if __name__ == "__main__":
    run_directory = train_sac(tyro.cli(SACConfig))
    print(f"Run completed: {run_directory}")
