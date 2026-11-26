#!/usr/bin/env python3
"""固定数据探针的机制消融（探索性，2026-11-13）。

在 run_fixed_data_correction.py 的同一数据与初始化上（shifted targets），检验四个解释：
  1. 优化器：Adam vs SGD（Adam 是否抹平了损失之间的幅度差异）；
  2. 参数子集：全部 / 只训 head / 只训 trunk（衰减是否主要在 trunk 里起作用）；
  3. 只用冲突样本训练（样本耦合是否稀释了冲突样本的信号）；
  4. 按“预测众数 atom 与目标的距离”分桶（CE 不感知支撑上的距离）。
每个条件用多个 minibatch 顺序重复。原脚本与原结果不变。
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import torch

from measure_mechanisms import collect_episodes, make_env
from probe_confident_wrong import ENV_ID, SEED, ROOT, load_models, ONLINE_TARGET_FALLBACK_USED
from run_fixed_data_correction import dataset, labels
from return_decomp.losses import huber_loss
from return_decomp.targets import categorical_brier_loss, categorical_cross_entropy, encode_scalar_target

METHODS = ("cat_huber", "cat_brier", "mean_ce")
CHECKPOINTS = (0, 25, 50, 100, 200, 400)
BUCKETS = ((1.0, 4.0), (4.0, 8.0), (8.0, float("inf")))  # 距离单位：bin


def conflict_mask(model, data, target):
    with torch.no_grad():
        p = model(data[0], data[1]).softmax(1)
        q = (p * model.support).sum(1)
        bins = encode_scalar_target(target, model.support)
        mode_prob, mode = p.max(1)
        width = model.support[1] - model.support[0]
        conflict = (mode_prob >= 0.9) & (bins.gather(1, mode[:, None]).flatten() <= 0.1) & ((q - target).abs() >= width)
        distance = (model.support[mode] - target).abs() / width
    return conflict, distance


def summarize(model, data, target, masks):
    with torch.no_grad():
        p = model(data[0], data[1]).softmax(1)
        q = (p * model.support).sum(1)
        overlap = (p * encode_scalar_target(target, model.support)).sum(1)
        err = (q - target).abs()
    out = {}
    for name, m in masks.items():
        n = int(m.sum())
        out[name] = {"n": n, "q_mae": float(err[m].mean()) if n else None,
                     "overlap": float(overlap[m].mean()) if n else None}
    return out


def loss_fn(method, logits, target, bins, support, beta):
    if method == "cat_huber":
        return huber_loss((logits.softmax(1) * support).sum(1), target, beta)
    if method == "cat_brier":
        return categorical_brier_loss(logits, bins)
    return categorical_cross_entropy(logits, bins)


def run(base, train, valid, train_target, valid_target, masks, batches, method, opt, lr, subset, beta):
    model = copy.deepcopy(base).train()
    head = set(model.head.parameters())
    params = [p for p in model.parameters()
              if subset == "all" or (subset == "head") == (p in head)]
    for p in model.parameters():
        p.requires_grad_(any(p is q for q in params))
    optimizer = (torch.optim.Adam(params, lr=lr) if opt == "adam" else torch.optim.SGD(params, lr=lr))
    bins = encode_scalar_target(train_target, model.support)
    rows = [{"update": 0, **summarize(model.eval(), valid, valid_target, masks)}]
    model.train()
    for update in range(1, len(batches) + 1):
        idx = batches[update - 1]
        loss = loss_fn(method, model(train[0][idx], train[1][idx]), train_target[idx], bins[idx], model.support, beta)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if update in CHECKPOINTS:
            rows.append({"update": update, **summarize(model.eval(), valid, valid_target, masks)})
            model.train()
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--initial-method", choices=("cat_huber", "mean_ce"), required=True)
    ap.add_argument("--orders", type=int, default=3)
    ap.add_argument("--sgd-lrs", type=float, nargs="+", default=(0.03, 0.3))
    ap.add_argument("--adam-lrs", type=float, nargs="+", default=(3e-4,))
    ap.add_argument("--no-conflict-only", action="store_true")
    ap.add_argument("--old-step", type=int, default=150_000)
    ap.add_argument("--new-step", type=int, default=250_000)
    ap.add_argument("--screen", action="store_true", help="只计算初始漂移大小，不训练")
    ap.add_argument("--lr-only", action="store_true", help="只跑 --adam-lrs 与 --sgd-lrs 的全参数条件（不跑 head/trunk）")
    ap.add_argument("--min-train-transitions", type=int, default=0)
    ap.add_argument("--min-valid-transitions", type=int, default=0)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    assert ENV_ID in ("dm_control/humanoid-walk-v0", "dm_control/humanoid-run-v0", "h1hand-slide-v0", "h1hand-run-v0"), ENV_ID
    torch.set_num_threads(1)
    torch.manual_seed(20261111)
    device = torch.device(args.device)
    env = make_env(ENV_ID, 0, 0, False, "", evaluation=True)()
    started = time.monotonic()
    try:
        # 与原探针相同：Cat-Huber 150k 行为策略、相同 rollout 种子、MeanCE 250k 目标。
        actor, _, _, _, _, cfg = load_models(env, "cat_huber", args.old_step, device)
        _, base, _, _, _, _ = load_models(env, args.initial_method, args.old_step, device)
        _, _, new_actor, new_t1, new_t2, _ = load_models(env, "mean_ce", args.new_step, device)
        # 训练集从 930_500 起连续收集（>=4 回合且 >= min_train 个样本），验证集紧接其后（>=2 回合且 >= min_valid）。
        # 对 1000 步回合的 DMC 任务，这与原先的 4+2 回合完全相同。
        tr_eps = collect_episodes(env, actor, torch.device("cpu"), seed=930_500,
                                  min_states=args.min_train_transitions, min_episodes=4)
        va_eps = collect_episodes(env, actor, torch.device("cpu"), seed=930_500 + len(tr_eps),
                                  min_states=args.min_valid_transitions, min_episodes=2)
        train = dataset(tr_eps, cfg["gamma"], cfg["n_step"], device)
        valid = dataset(va_eps, cfg["gamma"], cfg["n_step"], device)
        new = (new_actor, new_t1, new_t2)
        ytr, yva = labels(new, train), labels(new, valid)
        vconf, vdist = conflict_mask(base, valid, yva)
        tconf, _ = conflict_mask(base, train, ytr)
        masks = {"all": torch.ones_like(vconf), "conflict": vconf}
        for lo, hi in BUCKETS:
            masks[f"conflict_d{lo:g}-{hi:g}"] = vconf & (vdist >= lo) & (vdist < hi)
        conf_idx = tconf.nonzero().flatten()
        if args.screen:
            init = summarize(base.eval(), valid, yva, {"all": masks["all"], "conflict": vconf})
            out = {"env": ENV_ID, "seed": SEED, "initial_method": args.initial_method,
                   "old_step": args.old_step, "new_step": args.new_step,
                  "online_target_fallback": sorted(set(ONLINE_TARGET_FALLBACK_USED)), "valid_n": len(valid[0]),
                   "init_q_mae": init["all"]["q_mae"], "init_overlap": init["all"]["overlap"],
                   "conflict_n": int(vconf.sum()), "train_n": len(train[0])}
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(out, indent=2) + "\n")
            print("SCREEN", json.dumps(out), flush=True)
            return
        conditions = [("adam", lr, "all", "all") for lr in args.adam_lrs]
        if not args.lr_only:
            conditions += [("adam", cfg["critic_lr"], "head", "all"), ("adam", cfg["critic_lr"], "trunk", "all")]
        if not args.no_conflict_only:
            conditions.append(("adam", cfg["critic_lr"], "all", "conflict_only"))
        conditions += [("sgd", lr, "all", "all") for lr in args.sgd_lrs]
        result = {"protocol": "exploratory ablation of the fixed-data probe; shifted targets; same data and init as "
                              "run_fixed_data_correction.py", "initial_method": args.initial_method, "seed": SEED, "env": ENV_ID,
                  "online_target_fallback": sorted(set(ONLINE_TARGET_FALLBACK_USED)),
                  "old_step": args.old_step, "new_step": args.new_step,
                  "valid_mask_sizes": {k: int(v.sum()) for k, v in masks.items()},
                  "train_conflict_n": int(tconf.sum()), "train_n": len(train[0]),
                  "checkpoints": CHECKPOINTS, "buckets_bins": BUCKETS, "runs": []}
        for order in range(args.orders):
            gen = torch.Generator().manual_seed(20261111 + order)
            all_batches = torch.randint(0, len(train[0]), (400, cfg["batch_size"]), generator=gen).to(device)
            conf_batches = conf_idx[torch.randint(0, len(conf_idx), (400, cfg["batch_size"]), generator=gen).to(device)] \
                if len(conf_idx) else None
            for opt, lr, subset, data_sel in conditions:
                batches = all_batches if data_sel == "all" else conf_batches
                if batches is None:
                    continue
                for method in METHODS:
                    rows = run(base, train, valid, ytr, yva, masks, batches, method, opt, lr, subset, cfg["huber_beta"])
                    result["runs"].append({"order": order, "optimizer": opt, "lr": lr, "subset": subset,
                                           "data": data_sel, "method": method, "rows": rows})
                    last = rows[-1]
                    print(f"order{order} {opt}{lr:g} {subset:5s} {data_sel:13s} {method:9s} "
                          f"overlap all={last['all']['overlap']:.3f} conf={last['conflict']['overlap']} "
                          f"qmae all={last['all']['q_mae']:.2f}", flush=True)
        result["wall_seconds"] = time.monotonic() - started
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print("saved", args.output, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
