#!/usr/bin/env python3
"""分支 checkpoint 上的两个中介量：
  (i)  p⊤m：critic1 在自身当前 Bellman 目标（同一 checkpoint 的目标网络）two-hot 编码上的概率质量；
  (ii) trunk 特征有效秩：critic1.features 的奇异值熵指数 exp(H(σ/Σσ))。
每个起点实例用起点 actor 加探索噪声（0.1）在固定 reset 种子上采 4000 条 n=3 步转移，作为该实例所有分支共用的固定数据。
输出 mediators.json。
"""
from __future__ import annotations

import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from return_decomp.config import TrainConfig  # noqa: E402
from return_decomp.envs import make_env  # noqa: E402
from return_decomp.models import Actor  # noqa: E402
from return_decomp.targets import encode_scalar_target  # noqa: E402
from return_decomp.trainer import _critic  # noqa: E402

HERE = Path(__file__).resolve().parent
STEPS = (50_000, 100_000, 150_000)
N_TRANS, GAMMA, NSTEP = 4000, 0.975, 3


def build_config(cfg):
    return TrainConfig(**{k: v for k, v in cfg.items() if k in TrainConfig.__dataclass_fields__ and k != "output_dir"})


def collect(env, actor, seed0):
    rng = np.random.default_rng(seed0)
    low, high = env.action_space.low, env.action_space.high
    half = (high - low) / 2
    S, A, R, D, S2 = [], [], [], [], []
    k = 0
    while len(S) < N_TRANS:
        obs, _ = env.reset(seed=seed0 + k); k += 1
        ep = []
        while True:
            with torch.no_grad():
                a = actor(torch.as_tensor(obs, dtype=torch.float32)[None]).numpy()[0]
            a = np.clip(a + 0.1 * half * rng.standard_normal(a.shape), low, high).astype(np.float32)
            nxt, r, te, tr, _ = env.step(a)
            ep.append((np.asarray(obs, np.float32), a, float(r), np.asarray(nxt, np.float32), bool(te)))
            obs = nxt
            if te or tr:
                break
        for t in range(len(ep)):
            end = min(t + NSTEP, len(ep))
            S.append(ep[t][0]); A.append(ep[t][1])
            R.append(sum(GAMMA ** j * ep[t + j][2] for j in range(end - t)))
            D.append(0.0 if ep[end - 1][4] else GAMMA ** (end - t)); S2.append(ep[end - 1][3])
    idx = np.linspace(0, len(S) - 1, N_TRANS).astype(int)
    f = lambda x: torch.as_tensor(np.asarray(x)[idx], dtype=torch.float32)  # noqa: E731
    return f(S), f(A), f(R), f(D), f(S2)


def effective_rank(x):
    s = torch.linalg.svdvals(x - x.mean(0, keepdim=True))
    p = s / s.sum()
    return float(torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum()))


def measure(path, env, data):
    blob = torch.load(path, map_location="cpu", weights_only=True)
    tc = build_config(blob["config"])
    mk = lambda: _critic(tc, env.observation_space, env.action_space).eval()  # noqa: E731
    c1, t1, t2 = mk(), mk(), mk()
    c1.load_state_dict(blob["critic1"]); t1.load_state_dict(blob["target_critic1"]); t2.load_state_dict(blob["target_critic2"])
    ta = Actor(env.observation_space, env.action_space, tc.hidden_dim).eval(); ta.load_state_dict(blob["target_actor"])
    S, A, R, D, S2 = data
    with torch.no_grad():
        a2 = ta(S2)
        y = R + D * torch.minimum(t1.q_value(S2, a2).flatten(), t2.q_value(S2, a2).flatten())
        p = c1(S, A).softmax(1)
        m = encode_scalar_target(y, c1.support)
        overlap = (p * m).sum(1)
        ent = -(p * torch.log(p.clamp_min(1e-12))).sum(1)
        feats = c1.features(S, A)
    return {"overlap_mean": float(overlap.mean()), "overlap_median": float(overlap.median()),
            "entropy_mean": float(ent.mean()), "feature_eff_rank": effective_rank(feats)}


def main():
    torch.set_num_threads(4)
    sys.path.insert(0, str(HERE))
    import jobs as J
    instances = {**J.INSTANCES, **J.EARLY}
    done = {json.loads(Path(f).read_text())["job"]["id"]: json.loads(Path(f).read_text())
            for f in glob.glob(str(ROOT / "results/done/branch-adam-*.json"))}
    out = {}
    env = make_env(J.ENV_ID, 0, 0, False, "", evaluation=True)()
    for inst in instances:
        start = torch.load(HERE / "init" / f"{inst}.pt", map_location="cpu", weights_only=True)
        actor = Actor(env.observation_space, env.action_space, start["config"]["hidden_dim"]).eval()
        actor.load_state_dict(start["actor"])
        data = collect(env, actor, 970_000)
        for jid, rec in done.items():
            if f"-{inst}__" not in jid:
                continue
            name = Path(rec["run_dir"]).name
            row = {"instance": inst, "loss": rec["job"]["variant"], "seed": rec["job"]["seed"]}
            for step in STEPS:
                ck = ROOT / "outputs/checkpoints" / name / f"step_{step:09d}.pt"
                if ck.is_file():
                    row[str(step)] = measure(ck, env, data)
            out[jid] = row
        print(inst, sum(1 for v in out.values() if v["instance"] == inst), flush=True)
    (ROOT / "mediators.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
