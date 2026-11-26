"""复现队列复用已有的 500k 轨迹；仅允许训练设置一致的旧 run。"""
from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REUSE_STAGES = {
    "rep_dmc5": {
        "huber": "confirmatory-dmc3",
        "mean_ce": "confirmatory-dmc3",
    },
    "rep_h15": {
        "huber": "confirmatory-h1-3",
        "cat_huber": "factorial-e1-h1-cat-huber-2m",
        "mean_ce": "confirmatory-h1-3",
    },
}

# 仅评估/保存间隔、总训练长度和记录标签不同；以下字段会影响前 500k 的训练。
MATCHED_TRAINING = {
    "num_envs": 8,
    "cuda": True,
    "torch_deterministic": True,
    "actor_lr": 3e-4,
    "critic_lr": 3e-4,
    "buffer_size": 1_000_000,
    "batch_size": 256,
    "gamma": 0.975,
    "tau": 0.0025,
    "n_step": 3,
    "learning_starts": 25_000,
    "policy_frequency": 2,
    "policy_noise": 0.0,
    "noise_clip": 0.5,
    "exploration_noise": 0.1,
    "hidden_dim": 256,
    "layer_norm": True,
    "huber_beta": 0.3,
    "num_atoms": 51,
    "v_min": -10.0,
    "v_max": 40.0,
    "eval_episodes": 10,
    "log_frequency": 100,
}


def validate_training_config(config: dict, env_id: str, method: str, seed: int) -> None:
    expected = {"env_id": env_id, "critic_variant": method, "seed": seed,
                **MATCHED_TRAINING}
    mismatches = {key: (config.get(key), value) for key, value in expected.items()
                  if config.get(key) != value}
    if method == "p1_ce_aux" and config.get("auxiliary_loss_weight") != 1.0:
        mismatches["auxiliary_loss_weight"] = (config.get("auxiliary_loss_weight"), 1.0)
    if mismatches:
        raise ValueError(f"训练配置不匹配：{mismatches}")


def reusable_run(phase: str, env_id: str, method: str, seed: int) -> Path | None:
    """旧阶段 seeds 0–2 的 500k checkpoint；若不符合协议则拒绝复用。"""
    stage = REUSE_STAGES.get(phase, {}).get(method)
    if stage is None or seed >= 3:
        return None
    pattern = f"{stage}__{env_id.replace('/', '_')}__{method}__seed{seed}__*"
    for run_dir in sorted((ROOT / "outputs/runs").glob(pattern)):
        checkpoint = ROOT / "outputs/checkpoints" / run_dir.name / "step_000500000.pt"
        if not checkpoint.is_file():
            continue
        config = json.loads((run_dir / "config.json").read_text())
        validate_training_config(config, env_id, method, seed)
        expected_recording = {"total_timesteps": 2_000_001, "eval_frequency": 100_000,
                              "save_frequency": 500_000, "save_model": True}
        if any(config.get(key) != value for key, value in expected_recording.items()):
            raise ValueError(f"旧 run 记录协议不匹配：{run_dir}")
        return run_dir
    return None
