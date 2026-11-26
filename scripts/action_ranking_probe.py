#!/usr/bin/env python3
"""动作排序探针：critic 是否把同一状态下的候选动作排得和真实回报一致（2026-11-15）。

对一个 checkpoint（方法 × seed × 步数）：
1. 用该 checkpoint 的确定性 actor 从固定 reset 种子 rollout，等间隔取状态，并保存 MuJoCo 物理状态与步数计数。
2. 每个状态取 N 个候选动作：π(s) 本身，以及 π(s) 加高斯噪声（两档幅度）后截断到动作范围。
3. 对每个候选动作：把模拟器恢复到该状态，执行该动作，之后按同一确定性策略走 H-1 步，
   得到折扣蒙特卡洛回报 G（γ 与训练相同；H=200 时尾项 γ^200 < 0.7%）。这估计的是 Q^π(s,a)，
   与 TD3 target（确定性 target actor）所学的量一致。
4. 与 critic1 的 Q(s,a_i) 比较：Kendall τ、Spearman ρ、top-1 一致、选择 argmax Q 的回报损失（regret），
   以及 ∇_a Q(s,π(s)) 与回报对动作的局部线性拟合斜率之间的余弦（仅用小噪声档候选）。
结果写 JSON，供汇总脚本使用。只读 checkpoint，不训练。
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import kendalltau, spearmanr

ROOT = Path(__file__).resolve().parents[1]
import sys  # noqa: E402
sys.path.insert(0, str(ROOT / "src"))
from return_decomp.config import TrainConfig  # noqa: E402
from return_decomp.envs import make_env  # noqa: E402
from return_decomp.models import Actor  # noqa: E402
from return_decomp.trainer import _critic  # noqa: E402

STAGES = ("factorial-e1-humanoid-walk-500k", "factorial-e1-brier-humanoid-walk-500k",
          "factorial-gradient-paths-500k", "mechanism-gap2-early50k",
          "confirmatory-h1-3", "confirmatory-dmc3", "factorial-e1-h1-cat-huber-2m",
          "replication-h1-slide-500k-5seed", "replication-dmc-humanoid-run-500k-5seed")


def checkpoint(env_id: str, method: str, seed: int, step: int, extra_roots=()) -> Path:
    """在已知阶段（及服务器结果目录）中查找唯一的 checkpoint；同 seed 有中断与补跑时取含最终 checkpoint 的目录。"""
    safe = env_id.replace("/", "_")
    roots = [ROOT / "outputs/checkpoints", *map(Path, extra_roots)]
    dirs = [d for r in roots for st in STAGES for d in r.glob(f"{st}__{safe}__{method}__seed{seed}__*")]
    dirs += [d for r in map(Path, extra_roots) for d in r.glob(f"appg-*__{safe}__{method}__seed{seed}__*")]
    hits = [d for d in dirs if (d / f"step_{step:09d}.pt").is_file()]
    if len(hits) > 1:  # 中断与补跑并存时，只取跑完的那个（含最终 checkpoint）
        for final in ("step_002000001.pt", "step_001000001.pt", "step_000500001.pt"):
            done = [d for d in hits if (d / final).is_file()]
            if done:
                hits = done
                break
    if len(hits) != 1:
        raise FileNotFoundError(f"{env_id} {method} seed{seed} step{step}: {hits}")
    return hits[0] / f"step_{step:09d}.pt"


def load(path: Path, env):
    blob = torch.load(path, map_location="cpu", weights_only=True)
    cfg = blob["config"]
    tc = TrainConfig(**{k: v for k, v in cfg.items() if k in TrainConfig.__dataclass_fields__ and k != "output_dir"})
    actor = Actor(env.observation_space, env.action_space, cfg["hidden_dim"])
    actor.load_state_dict(blob["actor"])
    critic = _critic(tc, env.observation_space, env.action_space)
    critic.load_state_dict(blob["critic1"])
    return actor.eval(), critic.eval(), cfg


class Sim:
    """在 gym 包装器之下读写模拟器状态：两类环境都用 MuJoCo 积分状态（mjSTATE_INTEGRATION，含 warmstart）；
    DMC 另存 dm_control 的步数计数，HumanoidBench 另存 TimeLimit 计数。"""

    def __init__(self, env):
        import mujoco
        self.env, self.mj = env, mujoco
        self.spec = mujoco.mjtState.mjSTATE_INTEGRATION  # 含 warmstart，保证接触求解可重复
        self.dm = getattr(env.unwrapped, "_env", None)
        if self.dm is not None:   # DMC：dm_control 的 get_state 不含 warmstart，改用底层 MjModel / MjData
            self.model, self.data = self.dm.physics.model.ptr, self.dm.physics.data.ptr
        else:
            self.u = env.unwrapped
            self.model, self.data = self.u.model, self.u.data
            w = env
            while not hasattr(w, "_elapsed_steps"):
                w = w.env
            self.tl = w

    def snapshot(self):
        st = np.empty(self.mj.mj_stateSize(self.model, self.spec))
        self.mj.mj_getState(self.model, self.data, st, self.spec)
        return st, (self.dm._step_count if self.dm is not None else self.tl._elapsed_steps)

    def restore(self, snap):
        state, count = snap
        # 不调用 mj_forward：它会重新求解约束并覆盖刚恢复的 warmstart；下一次 mj_step 会重算所有派生量
        self.mj.mj_setState(self.model, self.data, state, self.spec)
        if self.dm is not None:
            # dm_control 分步推进：每步先 mj_step2 再预先 mj_step1。恢复后补一次 mj_step1，
            # 只重算位置 / 速度相关量，不调用约束求解器，warmstart 得以保留。
            self.mj.mj_step1(self.model, self.data)
            self.dm._step_count = count
            self.dm._reset_next_step = False   # 回合截断后 dm_control 会置位，否则下一步会被当作 reset
        else:
            self.tl._elapsed_steps = count


def act(actor, obs):
    with torch.no_grad():
        return actor(torch.as_tensor(obs, dtype=torch.float32)[None]).numpy()[0]


def rollout_return(env, sim, actor, snap, first_action, horizon, gamma):
    sim.restore(snap)
    disc = 1.0
    obs, r, term, trunc, _ = env.step(first_action)   # 用包装器返回的观测，保证与训练时的展平方式一致
    first_obs = obs.copy()
    g = float(r)
    for _ in range(horizon - 1):
        if term or trunc:
            break
        disc *= gamma
        obs, r, term, trunc, _ = env.step(act(actor, obs))
        g += disc * float(r)
    return g, first_obs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-id", default="dm_control/humanoid-walk-v0")
    ap.add_argument("--extra-checkpoint-root", action="append", default=[],
                    help="额外的 checkpoint 根目录（如服务器结果包解压后的 outputs/checkpoints）")
    ap.add_argument("--method", default=None, help="评估的方法（--build-pool 模式下不需要）")
    ap.add_argument("--build-pool", default=None,
                    help="逗号分隔的方法列表：用这些方法各自的策略等量取状态并生成共享候选动作，写入 --pool")
    ap.add_argument("--pool", type=Path, default=None, help="共享状态池文件：构建模式写出，评估模式读入")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--n-states", type=int, default=64)
    ap.add_argument("--episodes", type=int, default=4)
    ap.add_argument("--n-small", type=int, default=8, help="小噪声档候选数（用于梯度拟合）")
    ap.add_argument("--n-large", type=int, default=7, help="大噪声档候选数")
    ap.add_argument("--sigma-small", type=float, default=0.1)
    ap.add_argument("--sigma-large", type=float, default=0.4)
    ap.add_argument("--horizon", type=int, default=200)
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()
    torch.set_num_threads(1)
    t0 = time.time()
    env = make_env(args.env_id, 0, 0, False, "", evaluation=True)()
    sim = Sim(env)
    low, high = env.action_space.low, env.action_space.high
    half = (high - low) / 2
    rng = np.random.default_rng(1000 * args.seed + args.step // 1000)

    def collect(actor, n_states, episodes):
        """先完整 rollout 一个回合，再在 [20, 回合长度 - horizon) 内等间隔取状态，保证之后有完整的 H 步；
        回合因摔倒提前结束时可用状态更少，最多再试 4 倍回合数。"""
        per_ep = max(1, n_states // episodes)
        out, ep = [], 0
        while len(out) < n_states and ep < 4 * episodes:
            obs, _ = env.reset(seed=940_000 + ep); ep += 1
            traj = []
            while True:
                snap, obs_t = sim.snapshot(), obs.copy()
                obs, _, term, trunc, _ = env.step(act(actor, obs))
                traj.append((obs_t, snap, obs.copy()))
                if term or trunc:
                    break
            usable = len(traj) - args.horizon
            if usable <= 20:
                continue
            for i in np.linspace(20, usable - 1, min(per_ep, n_states - len(out))).astype(int):
                out.append(traj[i])
        return out, ep

    def candidates(a0):
        small = [np.clip(a0 + args.sigma_small * half * rng.standard_normal(a0.shape), low, high) for _ in range(args.n_small)]
        large = [np.clip(a0 + args.sigma_large * half * rng.standard_normal(a0.shape), low, high) for _ in range(args.n_large)]
        return np.stack([a0, *small, *large]).astype(np.float32)

    if args.build_pool:
        # 共享状态池：每个方法用自己的策略取等量状态；候选动作围绕该状态来源策略的 π(s) 生成，之后所有方法共用
        methods = args.build_pool.split(",")
        pool, sources = [], {}
        for m in methods:
            a_m, _, _ = load(checkpoint(args.env_id, m, args.seed, args.step, args.extra_checkpoint_root), env)
            st, ep = collect(a_m, args.n_states // len(methods), args.episodes)
            sources[m] = {"n": len(st), "episodes": ep}
            pool += [{"obs": o, "snap": sn, "cands": candidates(act(a_m, o)), "source": m} for o, sn, _ in st]
        import pickle
        args.pool.parent.mkdir(parents=True, exist_ok=True)
        args.pool.write_bytes(pickle.dumps({"env": args.env_id, "seed": args.seed, "step": args.step, "methods": methods,
                                            "sources": sources, "horizon": args.horizon, "states": pool}))
        print("pool written", args.pool, {m: v["n"] for m, v in sources.items()}, flush=True)
        env.close()
        return

    ckpt = checkpoint(args.env_id, args.method, args.seed, args.step, args.extra_checkpoint_root)
    actor, critic, cfg = load(ckpt, env)
    gamma = cfg["gamma"]
    rows = []
    if args.pool:
        import pickle
        pool = pickle.loads(args.pool.read_bytes())
        assert (pool["env"], pool["seed"], pool["step"]) == (args.env_id, args.seed, args.step), "池与 checkpoint 不匹配"
        items = [(d["obs"], d["snap"], d["cands"], d["source"]) for d in pool["states"]]
        ep = None
        env.reset(seed=0)   # 先 reset 一次：解除包装器的 reset 检查与 dm_control 的“需要 reset”标记；之后的快照恢复会覆盖这个状态
        # 自检：同一快照、同一动作重复两次的回报必须完全相同
        o, sn, c, _ = items[0]
        assert rollout_return(env, sim, actor, sn, c[0], args.horizon, gamma)[0] == \
            rollout_return(env, sim, actor, sn, c[0], args.horizon, gamma)[0], "restore not repeatable"
    else:
        states, ep = collect(actor, args.n_states, args.episodes)
        # 确定性自检：恢复状态后执行 π(s)，下一观测必须与原轨迹一致；同一动作重复两次的回报也必须一致
        obs, snap, nxt = states[0]
        g1, o1 = rollout_return(env, sim, actor, snap, act(actor, obs), args.horizon, gamma)
        g2, o2 = rollout_return(env, sim, actor, snap, act(actor, obs), args.horizon, gamma)
        assert np.allclose(o1, nxt, atol=1e-5) and g1 == g2, ("restore not exact", np.abs(o1 - nxt).max(), g1, g2)
        items = [(o, sn, candidates(act(actor, o)), args.method) for o, sn, _ in states]
    for obs, snap, cands, source in items:
        a0 = cands[0]
        G = np.array([rollout_return(env, sim, actor, snap, a, args.horizon, gamma)[0] for a in cands])
        s_t = torch.as_tensor(obs, dtype=torch.float32)[None].repeat(len(cands), 1)
        with torch.no_grad():
            Q = critic.q_value(s_t, torch.as_tensor(cands)).flatten().numpy()
        a_req = torch.tensor(a0[None], requires_grad=True)
        critic.q_value(torch.as_tensor(obs, dtype=torch.float32)[None], a_req).sum().backward()
        gq = a_req.grad.numpy()[0]
        # 回报对动作的局部线性拟合（π(s) 与小噪声档候选）
        X = cands[: 1 + args.n_small] - a0
        y = G[: 1 + args.n_small] - G[0]
        slope, *_ = np.linalg.lstsq(X, y, rcond=None)
        cos = float(gq @ slope / (np.linalg.norm(gq) * np.linalg.norm(slope) + 1e-12)) if not args.pool else float("nan")
        tau = kendalltau(Q, G).statistic if np.ptp(G) > 0 and np.ptp(Q) > 0 else np.nan
        rho = spearmanr(Q, G).statistic if np.ptp(G) > 0 and np.ptp(Q) > 0 else np.nan
        rows.append({"tau": float(tau), "rho": float(rho), "top1": bool(np.argmax(Q) == np.argmax(G)),
                     "regret": float(G.max() - G[np.argmax(Q)]), "G_range": float(np.ptp(G)), "G_pi": float(G[0]),
                     "Q_pi": float(Q[0]), "Q_range": float(np.ptp(Q)), "grad_cos": cos, "source": source})
    env.close()
    summ = {k: float(np.nanmean([r[k] for r in rows])) for k in ("tau", "rho", "top1", "regret", "G_range", "G_pi", "Q_pi", "Q_range", "grad_cos")}
    out = {"method": args.method, "seed": args.seed, "step": args.step, "env": args.env_id, "gamma": gamma,
           "checkpoint": str(ckpt.relative_to(ROOT)) if ckpt.is_relative_to(ROOT) else str(ckpt), "episodes_used": ep,
           "pool": str(args.pool) if args.pool else None,
           "n_states": len(rows), "n_candidates": 1 + args.n_small + args.n_large, "horizon": args.horizon,
           "sigma_small": args.sigma_small, "sigma_large": args.sigma_large, "summary": summ, "states": rows,
           "wall_seconds": time.time() - t0}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=1))
    print(args.method, args.seed, args.step, {k: round(v, 3) for k, v in summ.items()}, f"{out['wall_seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
