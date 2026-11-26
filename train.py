#!/usr/bin/env python3
"""Single entry point for all matched critic interventions."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import tyro

from return_decomp.config import TrainConfig
from return_decomp.trainer import train


if __name__ == "__main__":
    run_directory = train(tyro.cli(TrainConfig))
    print(f"Run completed: {run_directory}")
