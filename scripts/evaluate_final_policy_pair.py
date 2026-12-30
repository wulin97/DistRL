#!/usr/bin/env python3
"""同一批 reset seeds 下复评最终策略，并测 actor 动作邻域的 Q 峰值。"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch

from measure_mechanisms import ROOT, load_checkpoint, make_env, tensor


H1_TASKS = (
    "h1hand-run-v0", "h1hand-pole-v0", "h1hand-sit_simple-v0",
    "h1hand-slide-v0", "h1hand-stand-v0", "h1hand-walk-v0",
)
METHODS = ("mse", "huber", "mean_ce", "c51")
DEFAULT_OUT = ROOT / "outputs/mechanism_followup/final_policy_pair"


def final_checkpoint(env_id: str, method: str, seed: int) -> Path:
    stage = "confirmatory-core3" if env_id == "h1hand-pole-v0" else "confirmatory-h1-3"
    if method == "cat_huber":
        stage = "factorial-e1-h1-cat-huber-2m"
    safe_env = env_id.replace("/", "_")
    pattern = f"{stage}__{safe_env}__{method}__seed{seed}__*"
    paths = [p / "step_002000000.pt" for p in (ROOT / "outputs/checkpoints").glob(pattern)]
    complete = [p for p in paths if p.is_file()]
    if len(complete) != 1:
        raise FileNotFoundError(f"Expected one completed checkpoint for {pattern}, found {complete}")
    return complete[0]


def one_episode(env, actor, cfg, reset_seed: int, noisy: bool):
    observation, _ = env.reset(seed=reset_seed)
    rng = np.random.default_rng(50_000 + reset_seed - 30_000)
    states = []
    total = 0.0
    length = 0
    while True:
        with torch.no_grad():
            action = actor(tensor(observation, torch.device("cpu"))[None]).numpy()[0]
        if not noisy:
            states.append(np.asarray(observation, dtype=np.float32).copy())
        else:
            action = np.clip(
                action + rng.normal(size=action.shape) * actor.action_scale.numpy() * cfg["exploration_noise"],
                env.action_space.low, env.action_space.high,
            )
        observation, reward, terminated, truncated, _ = env.step(action)
        total += float(reward)
        length += 1
        if terminated or truncated:
            return {"return": total, "length": length, "terminated": int(terminated),
                    "truncated": int(truncated)}, states


def q_neighborhood(actor, critic, states: np.ndarray, noise_scale: float,
                   n_samples: int, batch_size: int, random_seed: int):
    generator = torch.Generator().manual_seed(random_seed)
    scale = actor.action_scale.detach()
    bias = actor.action_bias.detach()
    low, high = bias - scale, bias + scale
    records = []
    for start in range(0, len(states), batch_size):
        s = torch.from_numpy(states[start:start + batch_size])
        with torch.no_grad():
            hidden = torch.relu(actor.fc1(s))
            hidden = torch.relu(actor.fc2(hidden))
            pre_tanh = actor.fc_mu(hidden)
            actions = torch.tanh(pre_tanh) * scale + bias
        actions_for_grad = actions.detach().requires_grad_(True)
        q_at_actor = critic.q_value(s, actions_for_grad).flatten()
        grad = torch.autograd.grad(q_at_actor.sum(), actions_for_grad)[0].detach()
        with torch.no_grad():
            noise = torch.randn((len(s), n_samples, actions.shape[-1]), generator=generator)
            perturbed = (actions[:, None, :] + noise * scale * noise_scale).clamp(low, high)
            deltas = perturbed - actions[:, None, :]
            expanded_states = s[:, None, :].expand(-1, n_samples, -1).reshape(-1, s.shape[-1])
            noisy_q = critic.q_value(expanded_states, perturbed.reshape(-1, actions.shape[-1]))
            noisy_q = noisy_q.reshape(len(s), n_samples)
            raw_gap = q_at_actor.detach() - noisy_q.mean(dim=1)
            # 动作贴边时 clip 会让扰动均值非零；扣掉一阶项，避免把斜坡误认成尖峰。
            linear_adjusted = raw_gap + (grad * deltas.mean(dim=1)).sum(dim=1)
            normalized = (actions - bias) / scale
            records.append({
                "q_peak_raw": raw_gap.numpy(),
                "q_peak_linear_adjusted": linear_adjusted.numpy(),
                "q_noise_std": noisy_q.std(dim=1, unbiased=False).numpy(),
                "action_bound_dim_fraction": (normalized.abs() >= 0.98).float().mean(dim=1).numpy(),
                "pre_tanh_abs": pre_tanh.abs().mean(dim=1).numpy(),
                "tanh_derivative_mean": (1 - torch.tanh(pre_tanh).square()).mean(dim=1).numpy(),
                "action_grad_norm": grad.norm(dim=1).numpy(),
            })
    return {key: float(np.concatenate([r[key] for r in records]).mean()) for key in records[0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-id", required=True, choices=H1_TASKS)
    parser.add_argument("--method", required=True, choices=(*METHODS, "cat_huber"))
    parser.add_argument("--seed", type=int, required=True, choices=(0, 1, 2))
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--states", type=int, default=512)
    parser.add_argument("--noise-samples", type=int, default=32)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    if args.episodes < 1 or args.states < 1 or args.noise_samples < 2:
        raise ValueError("episodes/states must be positive and noise-samples >=2")
    torch.set_num_threads(1)
    checkpoint = final_checkpoint(args.env_id, args.method, args.seed)
    env = make_env(args.env_id, args.seed, 0, False, "", evaluation=True)()
    try:
        actor, critic1, _, cfg = load_checkpoint(env, checkpoint, torch.device("cpu"))
        episode_rows = []
        states = []
        for index in range(args.episodes):
            reset_seed = 30_000 + index
            for noisy in (False, True):
                result, visited = one_episode(env, actor, cfg, reset_seed, noisy)
                episode_rows.append({"env_id": args.env_id, "method": args.method,
                                     "seed": args.seed, "reset_seed": reset_seed,
                                     "execution": "noisy" if noisy else "deterministic", **result})
                if not noisy:
                    states.extend(visited)
        positions = np.linspace(0, len(states) - 1, min(args.states, len(states)), dtype=int)
        selected_states = np.stack([states[i] for i in positions])
        q_metrics = q_neighborhood(actor, critic1, selected_states, cfg["exploration_noise"],
                                   args.noise_samples, 64, 123_456 + args.seed)
    finally:
        env.close()
    by_execution = {mode: [r for r in episode_rows if r["execution"] == mode]
                    for mode in ("deterministic", "noisy")}
    summary = {"env_id": args.env_id, "method": args.method, "seed": args.seed,
               "checkpoint": str(checkpoint), "episodes": args.episodes,
               "sampled_states": len(selected_states), "noise_samples": args.noise_samples,
               "exploration_noise": cfg["exploration_noise"], **q_metrics}
    for mode, rows in by_execution.items():
        summary[f"{mode}_return_mean"] = mean(r["return"] for r in rows)
        summary[f"{mode}_return_sd"] = stdev(r["return"] for r in rows) if len(rows) > 1 else 0.0
        summary[f"{mode}_terminated_frac"] = mean(r["terminated"] for r in rows)
        summary[f"{mode}_length_mean"] = mean(r["length"] for r in rows)
    summary["noise_minus_deterministic_return"] = (
        summary["noisy_return_mean"] - summary["deterministic_return_mean"]
    )
    out = args.output_dir / args.env_id / f"{args.method}__seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    episode_path = out / "episodes.csv"
    with (out / "episodes.tmp").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(episode_rows[0]))
        writer.writeheader()
        writer.writerows(episode_rows)
    (out / "episodes.tmp").replace(episode_path)
    (out / "summary.tmp").write_text(json.dumps(summary, indent=2))
    (out / "summary.tmp").replace(out / "summary.json")
    print(json.dumps({key: summary[key] for key in (
        "env_id", "method", "seed", "deterministic_return_mean", "noisy_return_mean",
        "noise_minus_deterministic_return", "q_peak_raw", "q_peak_linear_adjusted")},
        ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
