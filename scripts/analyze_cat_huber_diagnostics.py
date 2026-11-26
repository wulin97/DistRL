#!/usr/bin/env python3
"""只读 E1 的 checkpoint/日志：检查熵、期望 Q、梯度敏感度和表示。"""
from __future__ import annotations

import csv
from pathlib import Path

import torch
from tensorboard.backend.event_processing.event_file_loader import EventFileLoader
from tensorboard.util.tensor_util import make_ndarray

from measure_mechanisms import (
    ROOT, checkpoint_path, collect_episodes, episode_states, feature_metrics,
    load_checkpoint, make_env, tensor,
)


ENV_ID = "dm_control/humanoid-walk-v0"
METHODS = ("cat_huber", "mean_ce")
STEPS = (50_000, 100_000, 150_000, 200_000, 250_000, 300_000, 500_000)
OUT = ROOT / "outputs/factorial_e1/diagnostics"
TAGS = ("loss/critic", "critic/q1_mean", "target/scalar_mean",
        "critic/q1_abs_target_error", "critic/grad_norm", "eval/mean_return")


def stage(method: str, seed: int) -> str:
    return ("mechanism-gap2-early50k" if method in {"mse", "huber", "mean_ce"} and seed <= 2
            else "factorial-e1-humanoid-walk-500k")


def find_one(base: Path, method: str, seed: int) -> Path:
    pattern = f"{stage(method, seed)}__dm_control_humanoid-walk-v0__{method}__seed{seed}__*"
    found = list(base.glob(pattern))
    if len(found) != 1:
        raise FileNotFoundError(f"Expected one run for {pattern}, found {found}")
    return found[0]


def load_logs(run_dir: Path):
    event_files = list(run_dir.glob("events.out.tfevents.*"))
    if len(event_files) != 1:
        raise FileNotFoundError(f"Expected one event file in {run_dir}")
    values = {}
    for event in EventFileLoader(str(event_files[0])).Load():
        if event.step not in STEPS or not event.HasField("summary"):
            continue
        row = values.setdefault(event.step, {})
        for value in event.summary.value:
            if value.tag in TAGS:
                row[value.tag.replace("/", "_")] = (float(make_ndarray(value.tensor))
                                                    if value.HasField("tensor") else float(value.simple_value))
    return values


def checkpoint_entropy_and_features(critic, states, actions):
    with torch.no_grad():
        logits = critic(states, actions)
        probabilities = logits.softmax(dim=1)
        q = (probabilities * critic.support[None, :]).sum(dim=1)
        entropy = -(probabilities * probabilities.clamp_min(1e-30).log()).sum(dim=1)
        # d E[Z] / d logit_i = p_i (z_i - E[Z]); 这是梯度敏感度，
        # 不是训练时真正的 d loss / d logit（后者还乘 Huber residual）。
        dq_dlogit = probabilities * (critic.support[None, :] - q[:, None])
        result = {
            "q_mean": float(q.mean()),
            "q_std": float(q.std(unbiased=False)),
            "entropy_nats_mean": float(entropy.mean()),
            "effective_atoms_exp_entropy": float(entropy.exp().mean()),
            "max_atom_probability_mean": float(probabilities.max(dim=1).values.mean()),
            "fraction_max_atom_gt_095": float((probabilities.max(dim=1).values > 0.95).float().mean()),
            "dq_dlogit_l2_mean": float(dq_dlogit.norm(dim=1).mean()),
        }
    result.update(feature_metrics(critic, states, actions))
    return result


def fixed_state_action_sets(env):
    result = {}
    refs = {
        "early_ref_50k": find_one(ROOT / "outputs/checkpoints", "mean_ce", 0) / "step_000050000.pt",
        "final_ref_2m": checkpoint_path(ENV_ID, "mean_ce", 0, 2_000_000),
    }
    for name, path in refs.items():
        actor, _, _, _ = load_checkpoint(env, path, torch.device("cpu"))
        episodes = collect_episodes(env, actor, torch.device("cpu"),
                                    seed=987_000, min_states=512)
        states = tensor(episode_states(episodes, 512), torch.device("cpu"))
        with torch.no_grad():
            actions = actor(states)
        result[name] = (states, actions)
    return result


def write_csv(path: Path, rows):
    fields = sorted(set().union(*(row.keys() for row in rows)))
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    env = make_env(ENV_ID, 0, 0, False, "", evaluation=True)()
    try:
        fixed_sets = fixed_state_action_sets(env)
        rows, log_rows = [], []
        for method in METHODS:
            for seed in range(10):
                run = find_one(ROOT / "outputs/runs", method, seed)
                checkpoint_dir = find_one(ROOT / "outputs/checkpoints", method, seed)
                logs = load_logs(run)
                for step in STEPS:
                    path = checkpoint_dir / f"step_{step:09d}.pt"
                    if not path.is_file():
                        raise FileNotFoundError(path)
                    actor, critic1, _, config = load_checkpoint(env, path, torch.device("cpu"))
                    if config["critic_variant"] != method:
                        raise ValueError(f"Checkpoint variant mismatch: {path}")
                    base = {"method": method, "seed": seed, "step": step,
                            "checkpoint": str(path)}
                    log_rows.append({**base, **logs.get(step, {})})
                    for name, (states, reference_actions) in fixed_sets.items():
                        with torch.no_grad():
                            current_actions = actor(states)
                        for action_source, actions in (("fixed_ref_actions", reference_actions),
                                                       ("current_actor_actions", current_actions)):
                            rows.append({**base, "state_action_set": f"{name}/{action_source}",
                                         **checkpoint_entropy_and_features(critic1, states, actions)})
                print(f"完成 {method} seed{seed}", flush=True)
    finally:
        env.close()
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "checkpoint_metrics.csv", rows)
    write_csv(OUT / "training_logs.csv", log_rows)
    print(f"写入 {len(rows)} 个 checkpoint×状态集指标及 {len(log_rows)} 个日志时间点", flush=True)


if __name__ == "__main__":
    main()
