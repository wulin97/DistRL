#!/usr/bin/env python3
"""附录 G 的完整运行矩阵（唯一真源）。run_queue.py 与 select_pilot_lr.py 都从这里读取。

所有 run：Humanoid-Walk，500,001 vector steps，8 env，每 50k 评估 10 个确定性回合，
在 250k 与终点保存 checkpoint，support [-10,40]（G.2 中乘以 c），其余超参为 TrainConfig 默认值
（与论文 E1 早期学习实验相同）。不使用 wandb。
"""
from __future__ import annotations

import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENV_ID = "dm_control/humanoid-walk-v0"
MAIN_SEEDS = (0, 1, 2, 3, 4)
PILOT_SEED = 100                      # 不与主实验 seed 重叠，避免用主 seed 选步长
PILOT_LRS = (0.03, 0.1, 0.3, 1.0)     # 依据固定数据探针扩大（原计划 {0.01,0.03,0.1}）
SGD_VARIANTS = ("mean_ce", "cat_brier", "cat_huber")
SPLIT_VARIANTS = ("split_brier_head_ce_trunk", "split_ce_head_brier_trunk")
SCALE_VARIANTS = ("huber", "cat_huber", "cat_brier", "mean_ce")
SCALES = (0.1, 10.0)
CHOSEN_LR_FILE = HERE / "chosen_lr.json"

COMMON = ["--total-timesteps", "500001", "--num-envs", "8",
          "--eval-frequency", "50000", "--eval-episodes", "10",
          "--save-model", "--save-frequency", "250000", "--no-track"]


def _scale_tag(c: float) -> str:
    return "c" + f"{c:g}".replace(".", "p")


def _job(stage, variant, seed, extra=(), env_id=ENV_ID, steps=500_001):
    support = ["--v-min", "-10.0", "--v-max", "40.0"]
    extra = list(extra)
    if "--v-min" in extra:
        support = []
    common = list(COMMON)
    if steps != 500_001:  # 更长预算：改步数，并在中点与终点保存 checkpoint
        common[common.index("--total-timesteps") + 1] = str(steps)
        common[common.index("--save-frequency") + 1] = str((steps - 1) // 2)
    args = ["--critic-variant", variant, "--seed", str(seed), "--experiment-stage", stage, "--env-id", env_id,
            *common, *support, *extra]
    if os.environ.get("APPG_SMOKE"):  # 仅用于流程演练：后出现的参数覆盖前面的
        args += ["--total-timesteps", "3000", "--learning-starts", "1000", "--eval-frequency", "1000",
                 "--eval-episodes", "1", "--save-frequency", "1000"]
    return {"id": f"{stage}__{variant}__seed{seed}", "stage": stage, "variant": variant, "seed": seed,
            "env_id": env_id, "args": args}


def pilot_jobs():
    return [_job(f"appg-g1a-pilot-lr{lr:g}", v, PILOT_SEED,
                 ["--critic-optimizer", "sgd", "--critic-lr", f"{lr:g}"])
            for v in SGD_VARIANTS for lr in PILOT_LRS]


def g1a_jobs():
    if not CHOSEN_LR_FILE.exists():
        raise FileNotFoundError("chosen_lr.json 不存在：先完成 pilot 并运行 select_pilot_lr.py")
    chosen = json.loads(CHOSEN_LR_FILE.read_text())["chosen_lr"]
    return [_job("appg-g1a-sgd", v, s, ["--critic-optimizer", "sgd", "--critic-lr", f"{chosen[v]:g}"])
            for v in SGD_VARIANTS for s in MAIN_SEEDS]


def g1b_jobs():
    return [_job("appg-g1b-split", v, s) for v in SPLIT_VARIANTS for s in MAIN_SEEDS]


def g2_jobs():
    jobs = []
    for c in SCALES:
        for v in SCALE_VARIANTS:
            for s in MAIN_SEEDS:
                jobs.append(_job(f"appg-g2-scale-{_scale_tag(c)}", v, s,
                                 ["--reward-scale", f"{c:g}", "--v-min", f"{-10 * c:g}", "--v-max", f"{40 * c:g}"]))
    return jobs


# 补充（2026-11-15）：拆分 critic 扩展到与 CE-Trunk 相同的另外两个任务，参照组为本地 5-seed 复现实验。
CROSS_TASK_ENVS = {"humanoid-run": "dm_control/humanoid-run-v0", "h1-slide": "h1hand-slide-v0"}


def g1b_x_jobs():
    return [_job(f"appg-g1b-split-{tag}", v, s, env_id=env)
            for tag, env in CROSS_TASK_ENVS.items() for v in SPLIT_VARIANTS for s in MAIN_SEEDS]


# 补充（2026-11-15）：CE-Trunk 在 HumanoidBench 上的检验。H1 任务上 MeanCE 的优势多在 500k 之后出现，
# 因此用 1M 预算；参照组为主矩阵中 Huber / MeanCE 的 2M runs（seeds 0–2）的前 1M。
H1_TRUNK_ENVS = {"h1-run": "h1hand-run-v0", "h1-walk": "h1hand-walk-v0", "h1-slide": "h1hand-slide-v0"}
TRUNK_VARIANTS = ("p1_ce_aux", "p1_huber_aux")  # CE-Trunk, CE-Trunk-Ctrl


def x_trunk_jobs():
    return [_job(f"appg-x-trunk-1m-{tag}", v, s, env_id=env, steps=1_000_001)
            for tag, env in H1_TRUNK_ENVS.items() for v in TRUNK_VARIANTS for s in MAIN_SEEDS]


# 补充（2026-11-15）：辅助 Brier 头（L = Huber + λ·Brier_aux），任务、预算与 seed 和已有 CE-Trunk 一一对应。
def x_auxbrier_jobs():
    jobs = [_job("appg-x-auxbrier-humanoid-walk", "p1_brier_aux", s) for s in range(10)]
    jobs += [_job("appg-x-auxbrier-humanoid-run", "p1_brier_aux", s, env_id="dm_control/humanoid-run-v0")
             for s in MAIN_SEEDS]
    # Humanoid-Run 的复现实验没有 CE-Trunk-Ctrl，在此补齐以完成三方比较
    jobs += [_job("appg-x-trunkctrl-humanoid-run", "p1_huber_aux", s, env_id="dm_control/humanoid-run-v0")
             for s in MAIN_SEEDS]
    jobs += [_job(f"appg-x-auxbrier-1m-{tag}", "p1_brier_aux", s, env_id=env, steps=1_000_001)
             for tag, env in H1_TRUNK_ENVS.items() for s in MAIN_SEEDS]
    return jobs


PHASES = {"pilot": pilot_jobs, "g1a": g1a_jobs, "g1b": g1b_jobs, "g2": g2_jobs, "g1b_x": g1b_x_jobs,
          "x_trunk": x_trunk_jobs, "x_auxbrier": x_auxbrier_jobs}

if __name__ == "__main__":
    for name, fn in PHASES.items():
        try:
            jobs = fn()
            print(f"{name}: {len(jobs)} runs, e.g. {jobs[0]['id']}")
        except FileNotFoundError as e:
            print(f"{name}: {e}")
