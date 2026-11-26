#!/usr/bin/env python3
"""固定数据/固定 actor-target 的小实验：比较三种损失经 Adam 后的纠错速度。"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch

from measure_mechanisms import collect_episodes, make_env
from probe_confident_wrong import ENV_ID, SEED, ROOT, load_models, nstep_arrays, target_values
from return_decomp.losses import huber_loss
from return_decomp.targets import categorical_brier_loss, categorical_cross_entropy, encode_scalar_target


def dataset(episodes, gamma: float, n_step: int, device: torch.device):
    arrays = nstep_arrays([("fixed_150k_policy", ep) for ep in episodes], gamma, n_step)
    return tuple(torch.as_tensor(x, device=device) for x in arrays[:5])


def labels(models, values):
    _, _, _, _, next_states = values
    with torch.no_grad():
        return target_values(*models, values[2], values[3], next_states)


def metrics(model, data, target, conflict):
    with torch.no_grad():
        p = model(data[0], data[1]).softmax(1)
        q = (p * model.support).sum(1)
        target_bins = encode_scalar_target(target, model.support)
        error = (q - target).abs()
        return {
            "q_mae_all": float(error.mean()),
            "q_mae_conflict": float(error[conflict].mean()) if conflict.any() else None,
            "target_support_mass_all": float((p * target_bins).sum(1).mean()),
            "target_support_mass_conflict": float((p * target_bins).sum(1)[conflict].mean()) if conflict.any() else None,
        }


def run_arm(base, train, valid, train_target, valid_target, conflict, indices,
            method: str, lr: float, beta: float, checkpoints: set[int]):
    model = copy.deepcopy(base).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    train_bins = encode_scalar_target(train_target, model.support)
    rows = [{"update": 0, **metrics(model.eval(), valid, valid_target, conflict)}]
    model.train()
    for update in range(1, len(indices) + 1):
        idx = indices[update - 1]
        logits = model(train[0][idx], train[1][idx])
        if method == "cat_huber":
            q = (logits.softmax(1) * model.support).sum(1)
            loss = huber_loss(q, train_target[idx], beta)
        elif method == "cat_brier":
            loss = categorical_brier_loss(logits, train_bins[idx])
        elif method == "mean_ce":
            loss = categorical_cross_entropy(logits, train_bins[idx])
        else:
            raise ValueError(method)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if update in checkpoints:
            rows.append({"update": update, **metrics(model.eval(), valid, valid_target, conflict)})
            model.train()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--updates", type=int, default=400)
    parser.add_argument("--train-episodes", type=int, default=4)
    parser.add_argument("--valid-episodes", type=int, default=2)
    parser.add_argument("--initial-method", choices=("cat_huber", "mean_ce"), default="cat_huber")
    parser.add_argument("--behavior-method", choices=("cat_huber", "mean_ce"), default="cat_huber")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "outputs/fixed_data_probe/result.json")
    args = parser.parse_args()
    if (ENV_ID, SEED) not in {
        ("dm_control/humanoid-walk-v0", 5),
        ("dm_control/humanoid-run-v0", 3),
    }:
        raise ValueError("本小试验只登记 Humanoid-Walk seed 5 或 Humanoid-Run seed 3")
    torch.set_num_threads(1)
    torch.manual_seed(20261111)
    device = torch.device(args.device)
    env = make_env(ENV_ID, 0, 0, False, "", evaluation=True)()
    started = time.monotonic()
    try:
        # 所有分支从同一个 critic 初始化；同一次实验的行为 actor 始终固定。
        actor, _, _, _, _, cfg = load_models(env, args.behavior_method, 150_000, device)
        _, base, _, _, _, _ = load_models(env, args.initial_method, 150_000, device)
        _, _, old_actor, old_t1, old_t2, _ = load_models(env, "mean_ce", 150_000, device)
        _, _, new_actor, new_t1, new_t2, _ = load_models(env, "mean_ce", 250_000, device)
        episodes = collect_episodes(env, actor, torch.device("cpu"), seed=930_500,
                                    min_episodes=args.train_episodes + args.valid_episodes)
        train_episodes = episodes[:args.train_episodes]
        valid_episodes = episodes[args.train_episodes:]
        train = dataset(train_episodes, cfg["gamma"], cfg["n_step"], device)
        valid = dataset(valid_episodes, cfg["gamma"], cfg["n_step"], device)
        old_models = old_actor, old_t1, old_t2
        new_models = new_actor, new_t1, new_t2
        train_labels = {"unchanged": labels(old_models, train), "shifted": labels(new_models, train)}
        valid_labels = {"unchanged": labels(old_models, valid), "shifted": labels(new_models, valid)}
        with torch.no_grad():
            p = base(valid[0], valid[1]).softmax(1)
            q = (p * base.support).sum(1)
            new_bins = encode_scalar_target(valid_labels["shifted"], base.support)
            mode_prob, mode = p.max(1)
            bin_width = base.support[1] - base.support[0]
            conflict = ((mode_prob >= 0.9)
                        & (new_bins.gather(1, mode[:, None]).flatten() <= 0.1)
                        & ((q - valid_labels["shifted"]).abs() >= bin_width))
        order = torch.randint(0, len(train[0]), (args.updates, cfg["batch_size"]),
                              generator=torch.Generator().manual_seed(20261111), device="cpu").to(device)
        checkpoints = {i for i in (5, 10, 25, 50, 100, 200, 400, args.updates) if i <= args.updates}
        result = {
            "protocol": "exploratory critic-only correction; fresh fixed rollouts, not original replay",
            "env_id": ENV_ID, "seed": SEED, "device": str(device),
            "starting_checkpoint": f"{args.initial_method} 150k; all arms identical weights, fresh Adam state",
            "target_unchanged": "mean_ce target actor/critics 150k",
            "target_shifted": "mean_ce target actor/critics 250k",
            "actor_policy_for_data": f"{args.behavior_method} 150k deterministic",
            "actor_target_frozen": True,
            "train_episodes": args.train_episodes, "valid_episodes": args.valid_episodes,
            "rollout_seed_base": 930_500,
            "train_transitions": len(train[0]), "valid_transitions": len(valid[0]),
            "valid_confident_wrong_n": int(conflict.sum()),
            "valid_target_shift_ge_one_bin_fraction": float(
                ((valid_labels["shifted"] - valid_labels["unchanged"]).abs() >= bin_width).float().mean()),
            "valid_target_shift_abs_median": float(
                (valid_labels["shifted"] - valid_labels["unchanged"]).abs().median()),
            "target_outside_support_fraction": {
                regime: float(((target < base.support[0]) | (target > base.support[-1])).float().mean())
                for regime, target in train_labels.items()
            },
            "updates": args.updates, "batch_size": cfg["batch_size"],
            "critic_lr": cfg["critic_lr"], "huber_beta": cfg["huber_beta"],
            "results": {},
        }
        for regime in ("unchanged", "shifted"):
            result["results"][regime] = {}
            for method in ("cat_huber", "cat_brier", "mean_ce"):
                rows = run_arm(base, train, valid, train_labels[regime], valid_labels[regime],
                               conflict, order, method, cfg["critic_lr"], cfg["huber_beta"], checkpoints)
                result["results"][regime][method] = rows
                print(f"{regime} {method}: held-out Q MAE {rows[0]['q_mae_all']:.4f} -> "
                      f"{rows[-1]['q_mae_all']:.4f}", flush=True)
        result["wall_seconds"] = time.monotonic() - started
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
        print(f"结果已保存：{args.output}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
