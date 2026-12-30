#!/usr/bin/env python3
"""分支训练运行矩阵（见 experiments/branch/README.md）。

从同一个 checkpoint（actor、两个 critic、目标网络）出发，只换 critic 损失继续在线训练 150k vector steps；
replay 与优化器状态从零开始，前 10k 步用加载的 actor 加探索噪声预采集（各分支相同）。
  stall  : MeanCE run 起飞前的快照 → 继续 CE / 改 Brier / 改 Cat-Huber
  rescue : Brier run 未起飞的快照   → 继续 Brier / 改 CE / 改 Cat-Huber
起点规则：stall 取首次 10 回合评估回报 > 50 之前至少 50k、且回报 < 20 的最后一个 50k 快照；
rescue 取 500k 内始终未起飞的 Brier seed 的 250k 快照。每个分支 5 个分支种子（1000–1004）。
由 experiments/online_tests/run_queue.py --jobs experiments/branch/jobs.py 读取。
"""
from __future__ import annotations

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
INIT = HERE / "init"          # 起点 checkpoint：init/<instance>.pt
ENV_ID = "dm_control/humanoid-walk-v0"
BRANCH_SEEDS = (1000, 1001, 1002, 1003, 1004)
LOSSES = ("mean_ce", "cat_brier", "cat_huber")
# 实例名 → (起点方法, 训练 seed, 起点步数)
INSTANCES = {
    "stall-hw-s4-250k": ("mean_ce", 4, 250_000),
    "stall-hw-s6-300k": ("mean_ce", 6, 300_000),
    "stall-hw-s8-200k": ("mean_ce", 8, 200_000),
    "rescue-hw-s0-250k": ("cat_brier", 0, 250_000),
    "rescue-hw-s1-250k": ("cat_brier", 1, 250_000),
    "rescue-hw-s7-250k": ("cat_brier", 7, 250_000),
}
# 聚焦问题：同 seeds 的早起点
EARLY = {f"early-hw-s{s}-{k}k": ("mean_ce", s, k * 1000) for s in (4, 6, 8) for k in (50, 100, 150)}
STEPS = 150_001
COMMON = ["--env-id", ENV_ID, "--total-timesteps", str(STEPS), "--num-envs", "8", "--learning-starts", "10000",
          "--eval-frequency", "10000", "--eval-episodes", "10", "--save-model", "--save-frequency", "50000",
          "--v-min", "-10.0", "--v-max", "40.0", "--no-track"]


def _job(instance, loss, seed, tag, extra=(), steps=STEPS):
    stage = f"branch-{tag}-{instance}"
    args = ["--critic-variant", loss, "--seed", str(seed), "--experiment-stage", stage,
            "--init-checkpoint", str(INIT / f"{instance}.pt"), *COMMON, *extra]
    if steps != STEPS:
        args += ["--total-timesteps", str(steps)]
    if os.environ.get("BRANCH_SMOKE"):
        args += ["--total-timesteps", "3000", "--learning-starts", "1000", "--eval-frequency", "1000",
                 "--eval-episodes", "1", "--save-frequency", "1000"]
    return {"id": f"{stage}__{loss}__seed{seed}", "stage": stage, "variant": loss, "seed": seed,
            "env_id": ENV_ID, "args": args}


def adam_jobs():
    return [_job(i, l, s, "adam") for i in INSTANCES for l in LOSSES for s in BRANCH_SEEDS]


def sgd_jobs():
    # 手稿在线 SGD 实验中三种损失均选中网格最大步长 1.0
    return [_job(i, l, s, "sgd", ["--critic-optimizer", "sgd", "--critic-lr", "1.0"])
            for i in INSTANCES for l in LOSSES for s in BRANCH_SEEDS]


def early_jobs():
    return [_job(i, l, s, "adam") for i in EARLY for l in LOSSES for s in BRANCH_SEEDS]


def early_long_jobs():
    # 协议 §9 补充：早起点分支延长到 400k，消除 150k 时 CE 也很少起飞造成的地板效应
    return [_job(i, l, s, "adamlong", steps=400_001) for i in EARLY for l in LOSSES for s in BRANCH_SEEDS]


def readout_jobs():
    # 协议 §10：Cat-Huber 坍缩检验，actor 读数温度 T=5（critic 训练不变）
    t5 = ["--actor-readout-temperature", "5"]
    jobs = [_job(i, "cat_huber", s, "readoutT5", t5, steps=400_001) for i in EARLY for s in BRANCH_SEEDS]
    jobs += [_job(i, "mean_ce", s, "readoutT5", t5, steps=400_001)
             for i in EARLY if i.endswith("-100k") for s in BRANCH_SEEDS]
    return jobs


def smoke_jobs():
    return [_job("stall-hw-s8-200k", l, 1000, "smoke") for l in LOSSES]


def rescue_long_jobs():
    # Brier 250k 起点续训 250k（总步数 500k），只比 MeanCE 与 Brier
    return [_job(i, l, s, "adamlong", steps=250_001) for i in INSTANCES if i.startswith("rescue")
            for l in ("mean_ce", "cat_brier") for s in BRANCH_SEEDS]


PHASES = {"adam": adam_jobs, "sgd": sgd_jobs, "early": early_jobs, "early_long": early_long_jobs, "rescue_long": rescue_long_jobs, "readout": readout_jobs, "smoke": smoke_jobs}

if __name__ == "__main__":
    for name, fn in PHASES.items():
        print(name, len(fn()))
