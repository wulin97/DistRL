#!/usr/bin/env python3
"""对现有确认实验 checkpoint 做只读机制试测。"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from return_decomp.envs import make_env  # noqa: E402
from return_decomp.models import Actor, CategoricalCritic, ScalarCritic  # noqa: E402


STAGES = {
    "dm_control/humanoid-walk-v0": "confirmatory-dmc3",
    "h1hand-run-v0": "confirmatory-h1-3",
}
METHODS = ("mse", "huber", "mean_ce", "c51")
STEPS = (500_000, 1_000_000, 1_500_000, 2_000_000)


def checkpoint_path(env_id: str, method: str, seed: int, step: int) -> Path:
    safe_env = env_id.replace("/", "_")
    pattern = f"{STAGES[env_id]}__{safe_env}__{method}__seed{seed}__*"
    found = list((ROOT / "outputs/checkpoints").glob(pattern))
    if len(found) != 1:
        raise FileNotFoundError(f"Expected exactly one run for {pattern}; found {len(found)}")
    path = found[0] / f"step_{step:09d}.pt"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def load_checkpoint(env, path: Path, device: torch.device):
    blob = torch.load(path, map_location="cpu", weights_only=True)
    cfg = blob["config"]
    actor = Actor(env.observation_space, env.action_space, cfg["hidden_dim"]).to(device)
    categorical = cfg["critic_variant"] in ("cat_huber", "cat_brier", "mean_ce", "hl_gauss", "c51")
    def critic():
        if categorical:
            return CategoricalCritic(
                env.observation_space, env.action_space, cfg["num_atoms"], cfg["v_min"],
                cfg["v_max"], cfg["hidden_dim"], cfg["layer_norm"],
            ).to(device)
        return ScalarCritic(env.observation_space, env.action_space, cfg["hidden_dim"], cfg["layer_norm"]).to(device)
    c1, c2 = critic(), critic()
    actor.load_state_dict(blob["actor"])
    c1.load_state_dict(blob["critic1"])
    c2.load_state_dict(blob["critic2"])
    return actor.eval(), c1.eval(), c2.eval(), cfg


def validate_final_pair(env_id: str, method: str, seed: int) -> None:
    old = torch.load(checkpoint_path(env_id, method, seed, 2_000_000), map_location="cpu", weights_only=True)
    final = torch.load(checkpoint_path(env_id, method, seed, 2_000_001), map_location="cpu", weights_only=True)
    for name in ("actor", "critic1", "critic2"):
        if old[name].keys() != final[name].keys():
            raise AssertionError(f"{method} seed={seed}: {name} keys differ")
        for key in old[name]:
            if not torch.equal(old[name][key], final[name][key]):
                raise AssertionError(f"{method} seed={seed}: {name}.{key} differs")


def tensor(x, device):
    return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)


def q_value(critic, states, actions):
    return critic.q_value(states, actions).flatten()


def policy_actions(actor, states):
    with torch.no_grad():
        return actor(states).detach()


def collect_episodes(env, actor, device, seed: int, min_states: int = 0, min_episodes: int = 1):
    """只用当前确定性策略 rollout；保留截断前的真实 next observation。"""
    episodes = []
    total_states = 0
    while len(episodes) < min_episodes or total_states < min_states:
        obs, _ = env.reset(seed=seed + len(episodes))
        rows = []
        while True:
            action = policy_actions(actor, tensor(obs, device)[None]).cpu().numpy()[0]
            next_obs, reward, terminated, truncated, _ = env.step(action)
            rows.append((np.asarray(obs, np.float32).copy(), np.asarray(action, np.float32).copy(),
                         float(reward), np.asarray(next_obs, np.float32).copy(), bool(terminated), bool(truncated)))
            obs = next_obs
            if terminated or truncated:
                break
        episodes.append(rows)
        total_states += len(rows)
    return episodes


def episode_states(episodes, limit: int):
    all_states = [row[0] for ep in episodes for row in ep]
    positions = np.linspace(0, len(all_states) - 1, min(limit, len(all_states)), dtype=int)
    return np.stack([all_states[i] for i in positions])


def critic_features(critic, states, actions):
    x = torch.cat((states, actions), dim=1)
    first = F.silu(critic.norm1(critic.fc1(x)))
    second = F.silu(critic.norm2(critic.fc2(first)))
    return first, second


def feature_metrics(critic, states, actions, delta: float = 0.01):
    with torch.no_grad():
        hidden = critic_features(critic, states, actions)
        result = {}
        for layer, values in enumerate(hidden, 1):
            values = values - values.mean(0, keepdim=True)
            singular = torch.linalg.svdvals(values)
            # 两种秩都报告，避免把阈值秩误称为 stable rank。
            result[f"layer{layer}_rank_delta"] = int((singular > delta * singular.max()).sum().item())
            result[f"layer{layer}_stable_rank"] = float((singular.square().sum() / singular.max().square()).item())
            raw = critic_features(critic, states, actions)[layer - 1].abs().mean(0)
            result[f"layer{layer}_dormant_frac"] = float((raw < delta * raw.mean()).float().mean().item())
    return result


def gradients(critic, states, actions):
    a = actions.detach().clone().requires_grad_(True)
    q = q_value(critic, states, a)
    return torch.autograd.grad(q.sum(), a)[0].detach()


def cosine(x, y):
    return F.cosine_similarity(x, y, dim=-1, eps=1e-8)


def inward_directions(actions, low, high, step, generator):
    """将越界的随机方向逐坐标反向；不裁剪动作或 Q 值。"""
    direction = F.normalize(torch.randn(actions.shape, generator=generator, device=actions.device), dim=-1)
    direction = torch.where(actions + 2 * step * direction > high, -direction.abs(), direction)
    direction = torch.where(actions + 2 * step * direction < low, direction.abs(), direction)
    valid = ((actions + 2 * step * direction >= low) & (actions + 2 * step * direction <= high)).all(-1)
    return direction, valid


def local_metrics(critic, states, actions, low, high, generator, n_dirs: int = 16,
                  curvature_n: int = 64):
    g0 = gradients(critic, states, actions)
    norms = g0.norm(dim=-1)
    result = {"grad_norm_mean": float(norms.mean()), "grad_norm_std": float(norms.std(unbiased=False))}
    d = torch.randn(actions.shape, generator=generator, device=actions.device)
    d = F.normalize(d, dim=-1)
    eps = 0.05 * (high - low).mean()
    perturbed = actions + eps * d
    valid = ((perturbed >= low) & (perturbed <= high)).all(-1)
    result["neighbor_valid_frac"] = float(valid.float().mean())
    result["neighbor_grad_cos"] = float(cosine(g0[valid], gradients(critic, states[valid], perturbed[valid])).mean()) if valid.any() else math.nan
    inward, inward_valid = inward_directions(actions, low, high, eps, generator)
    result["inward_neighbor_valid_frac"] = float(inward_valid.float().mean())
    result["inward_neighbor_grad_cos"] = float(cosine(g0[inward_valid], gradients(
        critic, states[inward_valid], (actions + eps * inward)[inward_valid])).mean()) if inward_valid.any() else math.nan
    # 在整套状态中均匀抽样，避免只分析第一段轨迹的前 64 步。
    selected = torch.linspace(0, len(states) - 1, curvature_n, device=states.device).long()
    s, a = states[selected], actions[selected]
    with torch.no_grad():
        q0 = q_value(critic, s, a)
        for relative_eps in (0.01, 0.05, 0.1):
            step = relative_eps * (high - low).mean()
            values, inward_values = [], []
            valid_total = 0
            inward_valid_total = 0
            for _ in range(n_dirs):
                direction = torch.randn(a.shape, generator=generator, device=a.device)
                direction = F.normalize(direction, dim=-1)
                plus, minus = a + step * direction, a - step * direction
                keep = ((plus >= low) & (plus <= high) & (minus >= low) & (minus <= high)).all(-1)
                valid_total += int(keep.sum())
                if keep.any():
                    values.append(((q_value(critic, s[keep], plus[keep]) + q_value(critic, s[keep], minus[keep])
                                    - 2 * q0[keep]) / step.square()).abs())
                inward, inward_valid = inward_directions(a, low, high, step, generator)
                inward_valid_total += int(inward_valid.sum())
                if inward_valid.any():
                    first = a[inward_valid] + step * inward[inward_valid]
                    second = a[inward_valid] + 2 * step * inward[inward_valid]
                    inward_values.append(((q_value(critic, s[inward_valid], second)
                                           - 2 * q_value(critic, s[inward_valid], first)
                                           + q0[inward_valid]) / step.square()).abs())
            result[f"curvature_abs_{relative_eps}"] = float(torch.cat(values).mean()) if values else math.nan
            result[f"curvature_valid_frac_{relative_eps}"] = valid_total / (len(a) * n_dirs)
            result[f"inward_curvature_abs_{relative_eps}"] = float(torch.cat(inward_values).mean()) if inward_values else math.nan
            result[f"inward_curvature_valid_frac_{relative_eps}"] = inward_valid_total / (len(a) * n_dirs)
    # 动作维数较小，直接构造 Hessian，比幂迭代更准确地得到最大代数特征值。
    a = a.detach().clone().requires_grad_(True)
    g = torch.autograd.grad(q_value(critic, s, a).sum(), a, create_graph=True)[0]
    columns = [torch.autograd.grad(g[:, i].sum(), a, retain_graph=i < a.shape[1] - 1)[0].detach()
               for i in range(a.shape[1])]
    h = torch.stack(columns, -1)
    h = 0.5 * (h + h.transpose(-1, -2))
    eigen = torch.linalg.eigvalsh(h)
    result["hessian_max_eig_mean"] = float(eigen[:, -1].mean())
    result["hessian_max_abs_eig_mean"] = float(eigen.abs().max(-1).values.mean())
    return result, g0


def value_metrics(actor, c1, c2, episodes, device, gamma: float, n_step: int):
    """MC 偏差与在线网络 n-step Bellman residual；均非训练时精确 TD target。"""
    bias, residual, disagreement, valid_mc, all_mc = [], [], [], 0, 0
    for ep in episodes:
        states = tensor(np.stack([r[0] for r in ep]), device)
        actions = tensor(np.stack([r[1] for r in ep]), device)
        with torch.no_grad():
            q1, q2 = q_value(c1, states, actions), q_value(c2, states, actions)
            disagreement.extend((q1 - q2).abs().cpu().tolist())
        suffix = 0.0
        returns = np.empty(len(ep), dtype=np.float64)
        for t in range(len(ep) - 1, -1, -1):
            suffix = ep[t][2] + gamma * suffix
            returns[t] = suffix
        # 真终止的短轨迹保留；只对时间截断的末 200 步做排除。
        mc_limit = len(ep) if ep[-1][4] else max(0, len(ep) - 200)
        all_mc += len(ep)
        valid_mc += mc_limit
        bias.extend((q1[:mc_limit].cpu().numpy() - returns[:mc_limit]).tolist())
        n_rewards, n_discounts, n_next = [], [], []
        for t in range(len(ep)):
            end = min(t + n_step, len(ep))
            n_rewards.append(sum(gamma ** j * ep[t+j][2] for j in range(end - t)))
            n_discounts.append(0.0 if ep[end-1][4] else gamma ** (end - t))
            n_next.append(ep[end-1][3])
        next_states = tensor(np.stack(n_next), device)
        with torch.no_grad():
            next_a = actor(next_states)
            next_q = torch.minimum(q_value(c1, next_states, next_a), q_value(c2, next_states, next_a))
            target = tensor(n_rewards, device) + tensor(n_discounts, device) * next_q
            residual.extend((q1 - target).cpu().tolist())
    def summarize(values, prefix):
        x = np.asarray(values, dtype=np.float64)
        return {f"{prefix}_mean": float(x.mean()) if len(x) else math.nan,
                f"{prefix}_abs_mean": float(np.abs(x).mean()) if len(x) else math.nan,
                f"{prefix}_std": float(x.std()) if len(x) else math.nan,
                f"{prefix}_p90": float(np.quantile(np.abs(x), 0.9)) if len(x) else math.nan}
    return {**summarize(bias, "mc_q_bias"), **summarize(residual, "online_td_residual"),
            **summarize(disagreement, "twin_abs_gap"), "mc_valid_states": valid_mc,
            "mc_total_states": all_mc}


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted(set().union(*(row.keys() for row in rows))))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-id", required=True, choices=STAGES)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--steps", nargs="+", type=int, default=STEPS)
    parser.add_argument("--common-states", type=int, default=4096)
    parser.add_argument("--own-states", type=int, default=512)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--curvature-states", type=int, default=64)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/mechanism_pilot")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    env = make_env(args.env_id, 0, 0, False, "", evaluation=True)()
    try:
        low = tensor(env.action_space.low, device)[None]
        high = tensor(env.action_space.high, device)[None]
        ref_path = checkpoint_path(args.env_id, "mean_ce", 0, 2_000_001)
        ref_actor, _, _, _ = load_checkpoint(env, ref_path, device)
        common_eps = collect_episodes(env, ref_actor, device, seed=987_000, min_states=args.common_states)
        common = tensor(episode_states(common_eps, args.common_states), device)
        fixed_actions = policy_actions(ref_actor, common)
        rows = []
        previous = {}
        for method in args.methods:
            for seed in args.seeds:
                validate_final_pair(args.env_id, method, seed)
                for step in args.steps:
                    path = checkpoint_path(args.env_id, method, seed, step)
                    actor, c1, c2, cfg = load_checkpoint(env, path, device)
                    episodes = collect_episodes(env, actor, device, seed=10_000 + seed * 100, min_episodes=args.episodes,
                                                min_states=args.own_states)
                    own = tensor(episode_states(episodes, args.own_states), device)
                    sets = {"common_fixed_action": (common, fixed_actions),
                            "common_current_actor": (common, policy_actions(actor, common)),
                            "own_current_actor": (own, policy_actions(actor, own))}
                    for set_name, (states, actions) in sets.items():
                        # 每个测量点使用独立固定随机流；重新运行得到相同结果。
                        generator = torch.Generator(device=device).manual_seed(1009 + seed * 37 + step + len(set_name))
                        local, grad = local_metrics(c1, states, actions, low, high, generator,
                                                    curvature_n=min(args.curvature_states, len(states)))
                        with torch.no_grad():
                            q1, q2 = q_value(c1, states, actions), q_value(c2, states, actions)
                        row = {"env_id": args.env_id, "method": method, "seed": seed, "step": step,
                               "state_set": set_name, "n_states": len(states), **local,
                               **feature_metrics(c1, states, actions),
                               "q1_mean": float(q1.mean()), "q2_mean": float(q2.mean()),
                               "twin_abs_gap_mean": float((q1 - q2).abs().mean())}
                        if set_name == "common_fixed_action":
                            key = (method, seed)
                            if key in previous:
                                old_q, old_grad = previous[key]
                                row["q_drift_abs_mean"] = float((q1 - old_q).abs().mean())
                                row["q_drift_rel_mean"] = float(((q1 - old_q).abs() / (old_q.abs() + 1.0)).mean())
                                row["checkpoint_grad_cos_mean"] = float(cosine(grad, old_grad).mean())
                            previous[key] = (q1.detach(), grad.detach())
                        if set_name == "own_current_actor":
                            row.update(value_metrics(actor, c1, c2, episodes, device, cfg["gamma"], cfg["n_step"]))
                            episode_returns = [sum(transition[2] for transition in ep) for ep in episodes]
                            row["rollout_return_mean"] = float(np.mean(episode_returns))
                            row["rollout_return_std"] = float(np.std(episode_returns))
                            row["rollout_episode_length_mean"] = float(np.mean([len(ep) for ep in episodes]))
                        rows.append(row)
                    print(f"done {args.env_id} {method} seed={seed} step={step}", flush=True)
        path = args.output_dir / f"{args.env_id.replace('/', '_')}.csv"
        write_rows(path, rows)
        metadata = {"env_id": args.env_id, "common_reference": str(ref_path), "common_states": args.common_states,
                    "own_states": args.own_states, "min_episodes_per_checkpoint": args.episodes,
                    "curvature_states": args.curvature_states, "methods": args.methods,
                    "seeds": args.seeds, "steps": args.steps,
                    "notes": ["online_td_residual uses online critics, not saved target critics",
                              "MC bias excludes last 200 states only for time-truncated episodes",
                              "common_fixed_action uses MeanCE seed0 final actor actions"]}
        path.with_suffix(".json").write_text(json.dumps(metadata, indent=2))
        print(path, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
