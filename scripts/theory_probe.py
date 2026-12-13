#!/usr/bin/env python3
"""理论检验探针。

一个实例 = 任务 × run × 时间点 t（目标快照 t'）。分阶段运行，结果写到
outputs/theory_probe/<实例名>/：

  build      固定 actor φ 的探索数据、φ 的 Bellman 目标（t' 的目标 critic）、评估状态与模拟器快照
  mcgrad     评估状态上的真实动作梯度 ∇_a Q^π（快照恢复 + 中心差分，两档 ε）与恢复复现检查
  reference  CE / Cat-Huber 参考点 θ*，参考点上的 Gauss–Newton 曲率（actor 相关子空间 + 全空间 Lanczos）
  refit      三种损失的 SGD 重拟合（各步长 × K 次重复）与 actor 梯度误差、Lemma 3 分解
  onestep    沿各 actor 梯度方向更新一步：一阶改善（快照 rollout）与整局回报变化
"""
from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from return_decomp.envs import make_env  # noqa: E402
from return_decomp.losses import huber_loss  # noqa: E402
from return_decomp.targets import categorical_brier_loss, categorical_cross_entropy, encode_scalar_target  # noqa: E402
from action_ranking_probe import Sim, checkpoint, load  # noqa: E402
import action_ranking_probe as _ARP  # noqa: E402
_ARP.STAGES = _ARP.STAGES + ("factorial-e3-policy-noise-02",)   # Dog-Run 等含目标网络的 2M run
from probe_confident_wrong import nstep_arrays  # noqa: E402

LOSSES = ("mean_ce", "cat_brier", "cat_huber")
LR_GRID = {"mean_ce": (0.03, 0.1, 0.3, 1.0), "cat_brier": (0.3, 1.0, 3.0, 10.0), "cat_huber": (1.0, 3.0, 10.0, 30.0)}
EPS = (0.1, 0.05)          # 平滑尺度 σ（动作半幅倍数）；EPS[0] 为主估计
HORIZON = 200


# ---------------------------------------------------------------- 通用
def out_dir(a) -> Path:
    d = ROOT / "outputs/theory_probe" / f"{a.env_id.split('/')[-1]}_{a.method}_seed{a.seed}_{a.step // 1000}k"
    d.mkdir(parents=True, exist_ok=True)
    return d


def flat(params):
    return torch.cat([p.reshape(-1) for p in params])


def unflat(vec, like):
    out, i = [], 0
    for p in like:
        out.append(vec[i:i + p.numel()].view_as(p)); i += p.numel()
    return out


def loss_fn(name, logits, y, bins, support, beta):
    if name == "mean_ce":
        return categorical_cross_entropy(logits, bins)
    if name == "cat_brier":
        return categorical_brier_loss(logits, bins)
    q = (logits.softmax(1) * support).sum(1)
    return huber_loss(q, y, beta)


def action_grads(critic, actor, states, create_graph=False):
    """返回 a=π(s)（对 actor 参数可导）与 ∇_a Q_θ(s,a)（逐状态）。"""
    a = actor(states)
    a_det = a.detach().requires_grad_(True)
    q = critic.q_value(states, a_det).sum()
    g = torch.autograd.grad(q, a_det, create_graph=create_graph)[0]
    return a, g


def actor_gradient(actor, states, dq):
    """G = mean_s Dπ(s)ᵀ dq(s)，对 actor 参数的扁平向量。"""
    a = actor(states)
    val = (a * dq.detach()).sum() / len(states)
    return flat(torch.autograd.grad(val, list(actor.parameters())))


def critic_actor_gradient(critic, actor, states):
    _, g = action_grads(critic, actor, states)
    return actor_gradient(actor, states, g)


# ---------------------------------------------------------------- build
def rollout_episode(env, actor, seed, noise_rng=None, sigma=0.0, low=None, high=None, half=None):
    obs, _ = env.reset(seed=seed)
    rows = []
    while True:
        with torch.no_grad():
            a = actor(torch.as_tensor(obs, dtype=torch.float32)[None]).numpy()[0]
        if noise_rng is not None:
            a = np.clip(a + sigma * half * noise_rng.standard_normal(a.shape), low, high).astype(np.float32)
        nxt, r, te, tr, _ = env.step(a)
        rows.append((np.asarray(obs, np.float32), np.asarray(a, np.float32), float(r),
                     np.asarray(nxt, np.float32), bool(te), bool(tr)))
        obs = nxt
        if te or tr:
            return rows


def build(a):
    d = out_dir(a)
    env = make_env(a.env_id, 0, 0, False, "", evaluation=True)()
    low, high = env.action_space.low, env.action_space.high
    half = (high - low) / 2
    actor, critic, cfg = load(checkpoint(a.env_id, a.method, a.seed, a.step), env)
    blob_t2 = torch.load(checkpoint(a.env_id, a.method, a.seed, a.step + a.shift), map_location="cpu", weights_only=True)
    t1, t2 = copy.deepcopy(critic), copy.deepcopy(critic)
    t1.load_state_dict(blob_t2["target_critic1"]); t2.load_state_dict(blob_t2["target_critic2"])
    rng = np.random.default_rng(1000 * a.seed + a.step // 1000)
    eps_train, eps_valid, n_tr, n_va, k = [], [], 0, 0, 0
    while n_tr < a.train_transitions or n_va < a.valid_transitions:
        ep = rollout_episode(env, actor, 950_000 + k, rng, 0.1, low, high, half); k += 1
        if n_tr < a.train_transitions:
            eps_train.append(ep); n_tr += len(ep)
        else:
            eps_valid.append(ep); n_va += len(ep)

    def arrays(eps):
        s, act, rbar, disc, s2, _ = nstep_arrays([("phi", e) for e in eps], cfg["gamma"], cfg["n_step"])
        s2t = torch.as_tensor(s2)
        with torch.no_grad():
            a2 = actor(s2t)
            boot = torch.minimum(t1.q_value(s2t, a2).flatten(), t2.q_value(s2t, a2).flatten())
        y = torch.as_tensor(rbar) + torch.as_tensor(disc) * boot
        return {"s": torch.as_tensor(s), "a": torch.as_tensor(act), "y": y.float()}

    train, valid = arrays(eps_train), arrays(eps_valid)
    # 评估状态：φ 的确定性 rollout，保存快照，等间隔取 64 个（之后至少还有 HORIZON 步）
    sim = Sim(env)
    states, ep, per_ep = [], 0, max(1, a.n_states // 4)
    while len(states) < a.n_states and ep < 40:
        obs, _ = env.reset(seed=960_000 + ep); ep += 1
        traj = []
        while True:
            snap = sim.snapshot()
            with torch.no_grad():
                act = actor(torch.as_tensor(obs, dtype=torch.float32)[None]).numpy()[0]
            nxt, _, te, tr, _ = env.step(act)
            traj.append((np.asarray(obs, np.float32).copy(), snap, np.asarray(nxt, np.float32).copy()))
            obs = nxt
            if te or tr:
                break
        usable = len(traj) - HORIZON
        if usable <= 20:
            continue
        for i in np.linspace(20, usable - 1, min(per_ep, a.n_states - len(states))).astype(int):
            states.append(traj[i])
    perm = np.random.default_rng(7).permutation(len(states))
    inst = {"env_id": a.env_id, "method": a.method, "seed": a.seed, "step": a.step, "shift": a.shift,
            "gamma": cfg["gamma"], "beta": cfg["huber_beta"], "train": train, "valid": valid,
            "eval_obs": np.stack([s[0] for s in states]), "eval_snaps": [s[1] for s in states],
            "eval_next_obs": np.stack([s[2] for s in states]),
            "select_idx": np.sort(perm[: len(states) // 2]), "report_idx": np.sort(perm[len(states) // 2:]),
            "behavior_episodes": [len(eps_train), len(eps_valid)], "eval_episodes": ep}
    (d / "instance.pkl").write_bytes(pickle.dumps(inst))
    info = {k: v for k, v in inst.items() if k in ("env_id", "method", "seed", "step", "shift", "gamma", "beta",
                                                     "behavior_episodes", "eval_episodes")}
    info.update(n_train=len(train["y"]), n_valid=len(valid["y"]), n_eval=len(states),
                y_mean=float(train["y"].mean()), y_std=float(train["y"].std()))
    (d / "instance.json").write_text(json.dumps(info, indent=1))
    print("build", info, flush=True)


# ---------------------------------------------------------------- 模拟器 worker
_W = {}


def _worker_init(env_id, actor_state, snaps):
    torch.set_num_threads(1)
    env = make_env(env_id, 0, 0, False, "", evaluation=True)()
    env.reset(seed=0)   # 包装器要求先 reset，之后才可恢复快照并 step
    from return_decomp.models import Actor
    actor = Actor(env.observation_space, env.action_space)
    if actor_state is not None:
        actor.load_state_dict(actor_state)
    actor.eval()
    _W.update(env=env, sim=Sim(env), actor=actor, snaps=snaps, base_state=actor_state)


def _act(actor, obs):
    with torch.no_grad():
        return actor(torch.as_tensor(obs, dtype=torch.float32)[None]).numpy()[0]


def _is_physics(exc):
    return "Physics" in type(exc).__name__ or "physics" in str(exc).lower()


def _safe_q(job):
    """物理发散（dm_control PhysicsError）时返回 NaN，汇总时计数。"""
    try:
        return _q_rollout(job)
    except Exception as exc:  # noqa: BLE001
        if not _is_physics(exc):
            raise
        _W["env"].reset(seed=0)
        return float("nan"), None


def _safe_j(job):
    try:
        return _episode_return(job)
    except Exception as exc:  # noqa: BLE001
        if not _is_physics(exc):
            raise
        _W["env"].reset(seed=0)
        return float("nan"), float("nan")


def _q_rollout(job):
    """job = (状态下标, 第一步动作, actor 参数增量或 None, γ)：恢复快照，执行第一步动作后按（未更新的）φ 走完 HORIZON。"""
    i, first, _, gamma = job
    env, sim, actor = _W["env"], _W["sim"], _W["actor"]
    sim.restore(_W["snaps"][i])
    obs, r, te, tr, _ = env.step(np.asarray(first, np.float32))
    first_obs, g, disc = obs.copy(), float(r), 1.0
    for _ in range(HORIZON - 1):
        if te or tr:
            break
        disc *= gamma
        obs, r, te, tr, _ = env.step(_act(actor, obs))
        g += disc * float(r)
    return g, first_obs


def _episode_return(job):
    """job = (reset 种子, actor 参数 state_dict, γ)：整局确定性回报（未折扣与折扣）。"""
    seed, state, gamma = job
    env = _W["env"]
    from return_decomp.models import Actor
    actor = Actor(env.observation_space, env.action_space); actor.load_state_dict(state); actor.eval()
    obs, _ = env.reset(seed=seed)
    total, dsum, disc = 0.0, 0.0, 1.0
    while True:
        obs, r, te, tr, _ = env.step(_act(actor, obs))
        total += float(r); dsum += disc * float(r); disc *= gamma
        if te or tr:
            return total, dsum


def pool(a, inst, actor_state):
    return mp.get_context("fork").Pool(a.workers, initializer=_worker_init,
                                       initargs=(inst["env_id"], actor_state, inst["eval_snaps"]))


def load_instance(a):
    d = out_dir(a)
    inst = pickle.loads((d / "instance.pkl").read_bytes())
    env = make_env(a.env_id, 0, 0, False, "", evaluation=True)()
    actor, critic, cfg = load(checkpoint(a.env_id, a.method, a.seed, a.step), env)
    return d, inst, env, actor, critic, cfg


# ---------------------------------------------------------------- mcgrad
def mcgrad(a):
    """真实动作梯度的平滑估计：对每个状态取 M 对反向扰动 ±δ（δ ~ N(0, σ² diag(half²))，截断到动作范围），
    回归 (G(a+δ) − G(a−δ))/2 ≈ ∇·δ（最小二乘）。估计的是高斯平滑后 Q^π 的梯度，σ 取训练探索噪声尺度。
    稳定性：同一 σ 下两半扰动的估计余弦（分半信度），以及两档 σ 之间的余弦。"""
    d, inst, env, actor, _, _ = load_instance(a)
    low, high = env.action_space.low, env.action_space.high
    half = (high - low) / 2
    obs = torch.as_tensor(inst["eval_obs"])
    with torch.no_grad():
        a0 = actor(obs).numpy()
    n, dim = a0.shape
    rng = np.random.default_rng(12345)
    jobs, keys, deltas = [], [], {}
    for i in range(n):
        for rep in range(2):                      # 复现检查：同一动作两次
            jobs.append((i, a0[i], None, inst["gamma"])); keys.append(("base", i, rep))
        for sig in a.sigmas:
            D = []
            for k in range(a.pairs):
                xi = sig * half * rng.standard_normal(dim)
                ap, am = np.clip(a0[i] + xi, low, high), np.clip(a0[i] - xi, low, high)
                D.append((ap - am) / 2)
                jobs.append((i, ap, None, inst["gamma"])); keys.append(("p", i, sig, k))
                jobs.append((i, am, None, inst["gamma"])); keys.append(("m", i, sig, k))
            deltas[(i, sig)] = np.stack(D)
    t0 = time.time()
    with pool(a, inst, actor.state_dict()) as p:
        res = p.map(_q_rollout, jobs, chunksize=16)
    G = {k: r[0] for k, r in zip(keys, res)}
    first_obs = {k: r[1] for k, r in zip(keys, res) if k[0] == "base"}
    repro_g = max(abs(G[("base", i, 0)] - G[("base", i, 1)]) for i in range(n))
    repro_obs = max(float(np.abs(first_obs[("base", i, 0)] - inst["eval_next_obs"][i]).max()) for i in range(n))

    def cos(x, y):
        return float((x * y).sum() / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))

    grads, halves, r2 = {}, {}, {}
    for sig in a.sigmas:
        gr, h1, h2, fit = np.zeros((n, dim)), np.zeros((n, dim)), np.zeros((n, dim)), []
        for i in range(n):
            D = deltas[(i, sig)]
            y = np.array([(G[("p", i, sig, k)] - G[("m", i, sig, k)]) / 2 for k in range(a.pairs)])
            gr[i] = np.linalg.lstsq(D, y, rcond=None)[0]
            m = a.pairs // 2
            h1[i] = np.linalg.lstsq(D[:m], y[:m], rcond=None)[0]
            h2[i] = np.linalg.lstsq(D[m:], y[m:], rcond=None)[0]
            ss = ((y - y.mean()) ** 2).sum()
            fit.append(1 - ((y - D @ gr[i]) ** 2).sum() / ss if ss > 1e-12 else float("nan"))
        grads[sig], halves[sig], r2[sig] = gr, (h1, h2), fit
    gstar = {s_: actor_gradient(actor, obs, torch.as_tensor(g, dtype=torch.float32)).detach() for s_, g in grads.items()}
    gh = {s_: [actor_gradient(actor, obs, torch.as_tensor(h, dtype=torch.float32)).detach().numpy() for h in hs]
          for s_, hs in halves.items()}
    q_pi = np.array([G[("base", i, 0)] for i in range(n)])
    informative = q_pi > 1e-3
    out = {"q_pi": q_pi.tolist(), "informative_states": int(informative.sum()),
           "repro_max_abs_return_diff": repro_g, "repro_max_abs_next_obs_diff": repro_obs,
           "sigmas": a.sigmas, "pairs": a.pairs, "rollouts": len(jobs), "seconds": time.time() - t0}
    for sig in a.sigmas:
        per = [cos(halves[sig][0][i], halves[sig][1][i]) for i in range(n) if informative[i]]
        out[f"sigma{sig}"] = {"split_half_state_cos_median": float(np.median(per)),
                              "split_half_gstar_cos": cos(*gh[sig]),
                              "regression_r2_median": float(np.nanmedian(np.array(r2[sig])[informative])),
                              "gstar_norm": float(gstar[sig].norm())}
    if len(a.sigmas) > 1:
        s0, s1 = a.sigmas[:2]
        out["cross_sigma_gstar_cos"] = cos(gstar[s0].numpy(), gstar[s1].numpy())
        out["cross_sigma_state_cos_median"] = float(np.median([cos(grads[s0][i], grads[s1][i]) for i in range(n) if informative[i]]))
    torch.save({"grad_a": {s_: torch.as_tensor(g, dtype=torch.float32) for s_, g in grads.items()}, "gstar": gstar,
                "q_pi": torch.as_tensor(q_pi)}, d / "mcgrad.pt")
    (d / "mcgrad.json").write_text(json.dumps(out, indent=1))
    print("mcgrad", {k: v for k, v in out.items() if k != "q_pi"}, flush=True)


# ---------------------------------------------------------------- 曲率
def ggn_matvec(critic, params, names, S, A, y, support, loss, beta, v):
    """Gauss–Newton 曲率乘向量：Σ_x J_xᵀ M_x J_x v / N。"""
    from torch.func import functional_call, jvp
    vt = tuple(unflat(v, params))
    f = lambda *ps: functional_call(critic, dict(zip(names, ps)), (S, A))  # noqa: E731
    logits, ju = jvp(f, tuple(params), vt)
    p = logits.softmax(1)
    def F(u):
        return p * u - p * (p * u).sum(1, keepdim=True)
    if loss == "mean_ce":
        w = F(ju)
    elif loss == "cat_brier":
        w = 2 * F(F(ju))
    else:
        fv = F(support.expand_as(p))                       # F v，逐样本
        q = (p * support).sum(1)
        inside = ((q - y).abs() < beta).float()[:, None]
        w = inside * fv * (fv * ju).sum(1, keepdim=True)
    logits2 = functional_call(critic, dict(zip(names, params)), (S, A))
    out = torch.autograd.grad(logits2, params, grad_outputs=w / len(S))
    return flat(out).detach()


def hessian_matvec(critic, params, S, A, y, bins, support, loss, beta, v):
    lval = loss_fn(loss, critic(S, A), y, bins, support, beta)
    g = torch.autograd.grad(lval, params, create_graph=True)
    hv = torch.autograd.grad(flat(g) @ v, params)
    return flat(hv).detach()


def fit_reference(critic0, inst, loss, iters, lr=3e-4, batch=1024, seed=0):
    critic = copy.deepcopy(critic0).train()
    tr, va = inst["train"], inst["valid"]
    sup = critic.support
    bins_tr, bins_va = encode_scalar_target(tr["y"], sup), encode_scalar_target(va["y"], sup)
    opt = torch.optim.Adam(critic.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    hist, best = [], None
    for it in range(1, iters + 1):
        idx = torch.randint(0, len(tr["y"]), (batch,), generator=g)
        l = loss_fn(loss, critic(tr["s"][idx], tr["a"][idx]), tr["y"][idx], bins_tr[idx], sup, inst["beta"])
        opt.zero_grad(); l.backward(); opt.step()
        if it % 500 == 0:
            with torch.no_grad():
                lv = float(loss_fn(loss, critic(va["s"], va["a"]), va["y"], bins_va, sup, inst["beta"]))
            hist.append((it, lv))
            if it >= 4000 and hist[-5][1] - lv < 1e-3 * abs(hist[-5][1]):   # 连续 2000 次下降 < 0.1%
                break
    return critic.eval(), hist


def full_grad_norm(critic, inst, loss):
    tr, sup = inst["train"], critic.support
    l = loss_fn(loss, critic(tr["s"], tr["a"]), tr["y"], encode_scalar_target(tr["y"], sup), sup, inst["beta"])
    return float(flat(torch.autograd.grad(l, list(critic.parameters()))).norm())


def actor_subspace(critic, actor, obs, k, seed=0):
    """zᵢ = Bᵀ yᵢ = ∇_θ ⟨yᵢ, G(θ)⟩，yᵢ 为 actor 参数空间的独立高斯向量；返回正交基。"""
    params = list(critic.parameters()); aparams = list(actor.parameters())
    gen = torch.Generator().manual_seed(seed)
    zs = []
    for _ in range(k):
        y = torch.randn(sum(p.numel() for p in aparams), generator=gen)
        from torch.func import functional_call, jvp
        anames = [n for n, _ in actor.named_parameters()]
        fa = lambda *ps: functional_call(actor, dict(zip(anames, ps)), (obs,))  # noqa: E731
        a0, du = jvp(fa, tuple(p.detach() for p in aparams), tuple(unflat(y, aparams)))   # Dπ y，逐状态
        a0 = a0.detach().requires_grad_(True)
        q = critic.q_value(obs, a0).sum()
        ga = torch.autograd.grad(q, a0, create_graph=True)[0]
        val = (ga * du.detach()).sum() / len(obs)
        zs.append(flat(torch.autograd.grad(val, params)).detach())
    Z = torch.linalg.qr(torch.stack(zs, 1))[0]
    return Z


def curvature(a):
    d, inst, env, actor, critic0, cfg = load_instance(a)
    torch.manual_seed(0)
    tr = inst["train"]; sup = critic0.support
    obs = torch.as_tensor(inst["eval_obs"])
    t0 = time.time()
    ref_ce, hist_ce = fit_reference(critic0, inst, "mean_ce", a.ref_iters)
    ref_h, hist_h = fit_reference(critic0, inst, "cat_huber", a.ref_iters)
    out = {"ref_history": {"mean_ce": hist_ce, "cat_huber": hist_h},
           "grad_norm": {"theta0_ce": full_grad_norm(critic0, inst, "mean_ce"),
                         "ref_ce": full_grad_norm(ref_ce, inst, "mean_ce"),
                         "ref_ce_brier": full_grad_norm(ref_ce, inst, "cat_brier"),
                         "theta0_huber": full_grad_norm(critic0, inst, "cat_huber"),
                         "ref_huber": full_grad_norm(ref_h, inst, "cat_huber")}}
    n_curv = min(len(tr["y"]), a.curv_samples)
    S, A, Y = tr["s"][:n_curv], tr["a"][:n_curv], tr["y"][:n_curv]
    bins = encode_scalar_target(Y, sup)
    res = {}
    for loss, ref in (("mean_ce", ref_ce), ("cat_brier", ref_ce), ("cat_huber", ref_h)):
        params = list(ref.parameters()); names = [n for n, _ in ref.named_parameters()]
        Z = actor_subspace(ref, actor, obs, a.subspace)
        HZ = torch.stack([ggn_matvec(ref, params, names, S, A, Y, sup, loss, cfg["huber_beta"], Z[:, i])
                          for i in range(Z.shape[1])], 1)
        M = Z.T @ HZ; M = (M + M.T) / 2
        ev = torch.linalg.eigvalsh(M).clamp_min(1e-12)
        # Lemma 1 残差：真实 Hessian 与 GGN 在子空间方向上的相对差
        resid = []
        for i in range(min(8, Z.shape[1])):
            hz = hessian_matvec(ref, params, S, A, Y, bins, sup, loss, cfg["huber_beta"], Z[:, i])
            resid.append(float((hz - HZ[:, i]).norm() / (hz.norm() + 1e-12)))
        # 全空间前若干特征值（Lanczos）
        from scipy.sparse.linalg import LinearOperator, eigsh
        P = Z.shape[0]
        op = LinearOperator((P, P), dtype=np.float64, matvec=lambda v: ggn_matvec(
            ref, params, names, S, A, Y, sup, loss, cfg["huber_beta"],
            torch.as_tensor(v, dtype=torch.float32).flatten()).double().numpy())
        top = np.sort(eigsh(op, k=a.lanczos_k, which="LA", tol=1e-3, return_eigenvectors=False))[::-1]
        res[loss] = {"subspace_eigs": ev.tolist(), "subspace_condition": float(ev.max() / ev.min()),
                     "subspace_delta": float((ev.max() - ev.min()) / (ev.max() + ev.min())),
                     "rayleigh_diag": torch.diagonal(M).tolist(), "lemma1_residual": resid,
                     "full_top_eigs": top.tolist()}
        print(loss, {k: v for k, v in res[loss].items() if k in ("subspace_condition", "subspace_delta")},
              "top", top[:3], flush=True)
    # 共同参考点上 H_B ⪯ H_C 的子空间检验：同一基 Z（CE 参考点）下 M_C − M_B 的最小特征值
    params = list(ref_ce.parameters()); names = [n for n, _ in ref_ce.named_parameters()]
    Z = actor_subspace(ref_ce, actor, obs, a.subspace)
    MC = Z.T @ torch.stack([ggn_matvec(ref_ce, params, names, S, A, Y, sup, "mean_ce", 0.3, Z[:, i]) for i in range(Z.shape[1])], 1)
    MB = Z.T @ torch.stack([ggn_matvec(ref_ce, params, names, S, A, Y, sup, "cat_brier", 0.3, Z[:, i]) for i in range(Z.shape[1])], 1)
    out["HC_minus_HB_min_eig"] = float(torch.linalg.eigvalsh((MC - MB + (MC - MB).T) / 2).min())
    out["HC_trace"], out["HB_trace"] = float(torch.trace(MC)), float(torch.trace(MB))
    out["curvature"] = res
    out["seconds"] = time.time() - t0
    torch.save({"ref_ce": ref_ce.state_dict(), "ref_huber": ref_h.state_dict()}, d / "reference.pt")
    (d / "curvature.json").write_text(json.dumps(out, indent=1))
    print("curvature done", {k: out[k] for k in ("grad_norm", "HC_minus_HB_min_eig")}, flush=True)


# ---------------------------------------------------------------- refit
def refit(a):
    d, inst, env, actor, critic0, cfg = load_instance(a)
    mc = torch.load(d / "mcgrad.pt", weights_only=False)
    refs = torch.load(d / "reference.pt", weights_only=False)
    ref = {"mean_ce": copy.deepcopy(critic0), "cat_huber": copy.deepcopy(critic0)}
    ref["mean_ce"].load_state_dict(refs["ref_ce"]); ref["cat_huber"].load_state_dict(refs["ref_huber"])
    ref["cat_brier"] = ref["mean_ce"]
    obs = torch.as_tensor(inst["eval_obs"])
    sel, rep = torch.as_tensor(inst["select_idx"]), torch.as_tensor(inst["report_idx"])
    ga_true = mc["grad_a"][EPS[0]]
    gstar = {"sel": actor_gradient(actor, obs[sel], ga_true[sel]), "rep": actor_gradient(actor, obs[rep], ga_true[rep])}
    tr, va = inst["train"], inst["valid"]; sup = critic0.support
    bins_tr = encode_scalar_target(tr["y"], sup)
    beta = cfg["huber_beta"]
    n = len(tr["y"])
    orders = [torch.randint(0, n, (a.updates, 256), generator=torch.Generator().manual_seed(100 + k)) for k in range(a.repeats)]
    results, finals = {}, {}
    t0 = time.time()
    for loss in LOSSES:
        for lr in LR_GRID[loss] + (("adam",) if a.adam else ()):
            arm = []
            for k in range(a.repeats):
                c = copy.deepcopy(critic0).train()
                opt = torch.optim.Adam(c.parameters(), lr=3e-4) if lr == "adam" else torch.optim.SGD(c.parameters(), lr=lr)
                for t in range(a.updates):
                    idx = orders[k][t]
                    l = loss_fn(loss, c(tr["s"][idx], tr["a"][idx]), tr["y"][idx], bins_tr[idx], sup, beta)
                    opt.zero_grad(); l.backward(); opt.step()
                c.eval()
                with torch.no_grad():
                    qerr = float((c.q_value(va["s"], va["a"]).flatten() - va["y"]).abs().mean())
                _, ga = action_grads(c, actor, obs)
                arm.append({"qerr": qerr, "ga": ga.detach(), "g_sel": actor_gradient(actor, obs[sel], ga[sel]),
                            "g_rep": actor_gradient(actor, obs[rep], ga[rep]), "theta": flat(c.parameters()).detach()})
            finals[(loss, lr)] = arm
            def summary(key, gs):
                G = torch.stack([x[key] for x in arm]); gbar = G.mean(0)
                V = float(((G - gbar) ** 2).sum(1).sum() / (len(arm) - 1))
                bias2 = float(((gbar - gs) ** 2).sum()) - V / len(arm)
                cos = float(gbar @ gs / (gbar.norm() * gs.norm() + 1e-12))
                return {"bias2": bias2, "var": V, "E": bias2 + V, "cos": cos, "gbar_norm": float(gbar.norm())}
            ga = torch.stack([x["ga"] for x in arm]).mean(0)
            cos_a = torch.nn.functional.cosine_similarity(ga[rep], ga_true[rep], dim=1)
            results[f"{loss}|{lr}"] = {"qerr": float(np.mean([x["qerr"] for x in arm])), "sel": summary("g_sel", gstar["sel"]),
                                       "rep": summary("g_rep", gstar["rep"]),
                                       "action_grad_cos_median": float(cos_a.median()),
                                       "action_grad_rel_err_median": float(((ga[rep] - ga_true[rep]).norm(dim=1) / (ga_true[rep].norm(dim=1) + 1e-12)).median())}
            print(loss, lr, {"qerr": round(results[f'{loss}|{lr}']['qerr'], 4), "E_sel": round(results[f'{loss}|{lr}']['sel']['E'], 6),
                             "cos_rep": round(results[f'{loss}|{lr}']['rep']['cos'], 3)}, flush=True)
    # 步长选择（写定规则）：选择半上 E 最小；对照：留出 Q 误差最小
    chosen = {}
    for loss in LOSSES:
        keys = [f"{loss}|{lr}" for lr in LR_GRID[loss]
                if np.isfinite(results[f"{loss}|{lr}"]["qerr"]) and np.isfinite(results[f"{loss}|{lr}"]["sel"]["E"])]
        chosen[loss] = {"by_E": min(keys, key=lambda k: results[k]["sel"]["E"]), "by_qerr": min(keys, key=lambda k: results[k]["qerr"])}
    # Lemma 3：ĝ − G(θ*) 与 B e（中心差分）在所选步长下的相对余项
    lemma3 = {}
    for loss in LOSSES:
        lr = float(chosen[loss]["by_E"].split("|")[1])
        r = ref[loss]; rparams = list(r.parameters())
        th_star = flat(rparams).detach()
        g_star_ref = critic_actor_gradient(r, actor, obs[rep]).detach()
        rel = []
        for x in finals[(loss, lr)]:
            e = x["theta"] - th_star
            h = 1e-2
            def G_at(theta):
                c = copy.deepcopy(r)
                for p, v in zip(c.parameters(), unflat(theta, rparams)):
                    p.data.copy_(v)
                return critic_actor_gradient(c, actor, obs[rep]).detach()
            Be = (G_at(th_star + h * e) - G_at(th_star - h * e)) / (2 * h)
            diff = x["g_rep"] - g_star_ref
            rel.append(float((diff - Be).norm() / (diff.norm() + 1e-12)))
        lemma3[loss] = {"rel_remainder": rel, "median": float(np.median(rel)),
                        "ref_offset_norm": float((g_star_ref - gstar["rep"]).norm()),
                        "e_norm_median": float(np.median([float((x["theta"] - th_star).norm()) for x in finals[(loss, lr)]]))}
    out = {"results": results, "chosen": chosen, "lemma3": lemma3, "gstar_norm_rep": float(gstar["rep"].norm()),
           "seconds": time.time() - t0, "updates": a.updates, "repeats": a.repeats}
    save = {loss: torch.stack([x["g_rep"] for x in finals[(loss, float(chosen[loss]["by_E"].split("|")[1]))]]) for loss in LOSSES}
    save_full = {}
    for rule in ("by_E", "by_qerr"):
        for loss in LOSSES:
            lr = float(chosen[loss][rule].split("|")[1])
            save_full[(rule, loss)] = torch.stack([actor_gradient(actor, obs, x["ga"]) for x in finals[(loss, lr)]])
    torch.save({"g_rep": save, "g_all": {loss: save_full[("by_E", loss)] for loss in LOSSES}, "g_all_rules": save_full},
               d / "refit.pt")
    (d / "refit.json").write_text(json.dumps(out, indent=1))
    print("chosen", chosen, "\nlemma3", {k: v["median"] for k, v in lemma3.items()}, flush=True)


# ---------------------------------------------------------------- onestep
def onestep(a):
    d, inst, env, actor, critic0, cfg = load_instance(a)
    mc = torch.load(d / "mcgrad.pt", weights_only=False)
    rf = torch.load(d / "refit.pt", weights_only=False)
    obs = torch.as_tensor(inst["eval_obs"])
    aparams = list(actor.parameters())
    gstar = actor_gradient(actor, obs, mc["grad_a"][EPS[0]])
    dirs = {"gstar": gstar, "theta0": critic_actor_gradient(critic0, actor, obs).detach()}   # theta0：checkpoint 自身 critic
    for loss in LOSSES:
        dirs[loss] = rf["g_all"][loss].mean(0)
    gen = torch.Generator().manual_seed(11)
    for r in range(3):
        z = torch.randn(gstar.numel(), generator=gen); dirs[f"random{r}"] = z / z.norm() * gstar.norm()
    base = flat(aparams).detach()

    def action_change(vec):
        c = copy.deepcopy(actor)
        for p, v in zip(c.parameters(), unflat(base + vec, aparams)):
            p.data.copy_(v)
        with torch.no_grad():
            return float((c(obs) - actor(obs)).norm(dim=1).mean()), c
    # η 网格：g* 方向的平均动作改变量为目标值
    etas = []
    for target in a.action_targets:
        lo, hi = 0.0, 1.0
        while action_change(hi * gstar)[0] < target:
            hi *= 2
        for _ in range(40):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if action_change(mid * gstar)[0] < target else (lo, mid)
        etas.append(hi)
    variants = []
    for name, v in dirs.items():
        for target, eta in zip(a.action_targets, etas):
            variants.append((name, "same_eta", target, eta * v))
            if name in LOSSES or name == "theta0":
                variants.append((name, "same_norm", target, eta * v / v.norm() * gstar.norm()))
    gamma = inst["gamma"]
    jobs_q, jobs_j, meta = [], [], []
    for vi, (name, mode, target, vec) in enumerate(variants):
        dA, c = action_change(vec)
        with torch.no_grad():
            a_new = c(obs).numpy()
        meta.append({"dir": name, "mode": mode, "target": target, "param_norm": float(vec.norm()), "action_change": dA})
        jobs_q += [(i, a_new[i], None, gamma) for i in range(len(obs))]
        jobs_j += [(910_000 + r, c.state_dict(), gamma) for r in range(a.resets)]
    jobs_j += [(910_000 + r, actor.state_dict(), gamma) for r in range(a.resets)]
    t0 = time.time()
    with pool(a, inst, actor.state_dict()) as p:
        q = np.array([x[0] for x in p.map(_safe_q, jobs_q, chunksize=8)]).reshape(len(variants), len(obs))
        J = np.array(p.map(_safe_j, jobs_j, chunksize=2)).reshape(len(variants) + 1, a.resets, 2)
    q0 = mc["q_pi"].numpy()
    for vi, m in enumerate(meta):
        dq = q[vi] - q0
        m["physics_failures"] = int(np.isnan(dq).sum() + np.isnan(J[vi, :, 0]).sum())
        m["first_order_improvement"] = float(np.nanmean(dq))
        m["first_order_se"] = float(np.nanstd(dq, ddof=1) / np.sqrt(np.isfinite(dq).sum()))
        dj = J[vi, :, 0] - J[-1, :, 0]
        m["return_change"] = float(np.nanmean(dj)); m["return_change_se"] = float(np.nanstd(dj, ddof=1) / np.sqrt(np.isfinite(dj).sum()))
        m["discounted_return_change"] = float(np.nanmean(J[vi, :, 1] - J[-1, :, 1]))
    D = {loss: float(gstar @ (dirs["mean_ce"] - dirs[loss])) for loss in ("cat_brier", "cat_huber")}
    cosines = {name: float(v @ gstar / (v.norm() * gstar.norm())) for name, v in dirs.items()}
    print("etas", etas, flush=True)
    out = {"etas": etas, "action_targets": a.action_targets, "D_X": D, "cos_to_gstar": cosines,
           "J_base": J[-1, :, 0].tolist(), "variants": meta, "seconds": time.time() - t0}
    (d / "one_step.json").write_text(json.dumps(out, indent=1))
    for m in meta:
        print(f"{m['dir']:10s} {m['mode']:9s} dA={m['action_change']:.3f}  ΔQ1={m['first_order_improvement']:+.4f}±{m['first_order_se']:.4f}"
              f"  ΔJ={m['return_change']:+.2f}±{m['return_change_se']:.2f}  fail={m['physics_failures']}", flush=True)
    print("cos", cosines, "D", D, flush=True)


# ---------------------------------------------------------------- dirderiv
def _dd_init(env_id, base, dirs):
    _worker_init(env_id, None, [])
    _W.update(base=base, dirs=dirs, cache_key=None)


def _dd_episode(job):
    """job = (reset 种子, 方向名, 符号, 参数步长 h, γ)：φ ± h v 的整局确定性回报。"""
    seed, name, sign, h, gamma = job
    from return_decomp.models import Actor
    env = _W["env"]
    key = (name, sign, h)
    if _W.get("cache_key") != key:
        actor = Actor(env.observation_space, env.action_space)
        vec = _W["base"] + (0.0 if name == "base" else sign * h) * (_W["dirs"][name] if name != "base" else 0)
        torch.nn.utils.vector_to_parameters(torch.as_tensor(vec, dtype=torch.float32), actor.parameters()); actor.eval()
        _W.update(actor_dd=actor, cache_key=key)
    actor = _W["actor_dd"]
    try:
        obs, _ = env.reset(seed=seed)
        total = 0.0
        while True:
            obs, r, te, tr, _ = env.step(_act(actor, obs))
            total += float(r)
            if te or tr:
                return total
    except Exception as exc:  # noqa: BLE001
        if not _is_physics(exc):
            raise
        env.reset(seed=0)
        return float("nan")


def dirderiv(a):
    """参数空间方向导数：对单位方向 v，取 h 使评估状态上的平均动作改变量为给定值，
    在共同 reset 上成对估计 (J(φ+hv) − J(φ−hv)) / 2，并换算为每单位动作改变量。"""
    d, inst, env, actor, critic0, cfg = load_instance(a)
    obs = torch.as_tensor(inst["eval_obs"])
    aparams = list(actor.parameters())
    base = torch.nn.utils.parameters_to_vector(aparams).detach()
    raw = {"theta0": critic_actor_gradient(critic0, actor, obs).detach()}
    mcp = d / "mcgrad.pt"
    if mcp.exists():
        raw["gstar_mc"] = torch.load(mcp, weights_only=False)["gstar"][EPS[0]]
    rfp = d / "refit.pt"
    if rfp.exists() and a.include_refit:
        rules = torch.load(rfp, weights_only=False).get("g_all_rules", {})
        for loss in LOSSES:
            if ("by_qerr", loss) in rules:
                raw[loss] = rules[("by_qerr", loss)].mean(0)
    gen = torch.Generator().manual_seed(2024)
    for r in range(a.n_random):
        raw[f"random{r}"] = torch.randn(base.numel(), generator=gen)
    dirs = {k: (v / v.norm()).double().numpy() for k, v in raw.items() if torch.isfinite(v).all() and v.norm() > 0}

    def action_change(vec):
        c = copy.deepcopy(actor)
        torch.nn.utils.vector_to_parameters(base + vec, c.parameters())
        with torch.no_grad():
            return float((c(obs) - actor(obs)).norm(dim=1).mean())
    steps = {}
    for name, v in dirs.items():
        vt = torch.as_tensor(v, dtype=torch.float32)
        for target in a.dd_targets:
            lo, hi = 0.0, 1.0
            while action_change(hi * vt) < target:
                hi *= 2
            for _ in range(40):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if action_change(mid * vt) < target else (lo, mid)
            steps[(name, target)] = hi
    seeds = [930_000 + r for r in range(a.dd_resets)]
    jobs = [(sd, "base", 1, 0.0, inst["gamma"]) for sd in seeds]
    for (name, target), h in steps.items():
        for sign in (1, -1):
            jobs += [(sd, name, sign, h, inst["gamma"]) for sd in seeds]
    t0 = time.time()
    ctx = mp.get_context("fork")
    with ctx.Pool(a.workers, initializer=_dd_init, initargs=(inst["env_id"], base.double().numpy(), dirs)) as p:
        res = p.map(_dd_episode, jobs, chunksize=max(1, a.dd_resets // 4))
    R = dict(zip([(j[1], j[2], j[3], j[0]) for j in jobs], res))
    J0 = np.array([R[("base", 1, 0.0, sd)] for sd in seeds])
    rows = []
    for (name, target), h in steps.items():
        jp = np.array([R[(name, 1, h, sd)] for sd in seeds]); jm = np.array([R[(name, -1, h, sd)] for sd in seeds])
        diff = (jp - jm) / 2 / target                      # 每单位平均动作改变量
        ok = np.isfinite(diff)
        rows.append({"dir": name, "action_change": target, "h": h, "deriv": float(np.nanmean(diff)),
                     "se": float(np.nanstd(diff, ddof=1) / np.sqrt(ok.sum())), "n": int(ok.sum()),
                     "plus_minus_base": float(np.nanmean(jp - J0)), "minus_minus_base": float(np.nanmean(jm - J0)),
                     "curvature_term": float(np.nanmean((jp + jm) / 2 - J0))})
    out = {"J_base_mean": float(J0.mean()), "J_base_sd": float(J0.std(ddof=1)), "resets": a.dd_resets,
           "targets": a.dd_targets, "rows": rows, "seconds": time.time() - t0,
           "cos_between": {f"{x}|{y}": float(np.dot(dirs[x], dirs[y])) for x in dirs for y in dirs
                           if x < y and not (x.startswith("random") and y.startswith("random"))}}
    (d / "dirderiv.json").write_text(json.dumps(out, indent=1))
    for target in a.dd_targets:
        rnd = [r["deriv"] for r in rows if r["dir"].startswith("random") and r["action_change"] == target]
        print(f"--- action change {target}: random null mean {np.mean(rnd):+.1f} sd {np.std(rnd, ddof=1):.1f} (n={len(rnd)})")
        for r in rows:
            if r["action_change"] == target and not r["dir"].startswith("random"):
                z = (r["deriv"] - np.mean(rnd)) / np.std(rnd, ddof=1)
                print(f"   {r['dir']:10s} deriv {r['deriv']:+8.1f} ± {r['se']:5.1f}   z vs null {z:+.2f}   curv {r['curvature_term']:+.1f}")
    print("J_base", out["J_base_mean"], "seconds", out["seconds"], flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=("build", "mcgrad", "reference", "refit", "onestep", "dirderiv"))
    ap.add_argument("--env-id", default="dm_control/humanoid-walk-v0")
    ap.add_argument("--method", default="mean_ce")
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--step", type=int, default=200_000)
    ap.add_argument("--shift", type=int, default=50_000)
    ap.add_argument("--train-transitions", type=int, default=8000)
    ap.add_argument("--valid-transitions", type=int, default=2000)
    ap.add_argument("--n-states", type=int, default=64)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--ref-iters", type=int, default=30_000)
    ap.add_argument("--curv-samples", type=int, default=4000)
    ap.add_argument("--subspace", type=int, default=32)
    ap.add_argument("--lanczos-k", type=int, default=20)
    ap.add_argument("--updates", type=int, default=400)
    ap.add_argument("--repeats", type=int, default=4)
    ap.add_argument("--adam", action="store_true")
    ap.add_argument("--resets", type=int, default=10)
    ap.add_argument("--sigmas", type=float, nargs="+", default=list(EPS))
    ap.add_argument("--pairs", type=int, default=128)
    ap.add_argument("--dd-resets", type=int, default=200)
    ap.add_argument("--dd-targets", type=float, nargs="+", default=[0.05, 0.1, 0.2])
    ap.add_argument("--n-random", type=int, default=10)
    ap.add_argument("--include-refit", action="store_true")
    ap.add_argument("--action-targets", type=float, nargs="+", default=[0.003, 0.01, 0.03, 0.1])
    a = ap.parse_args()
    torch.set_num_threads(8)
    {"build": build, "mcgrad": mcgrad, "reference": curvature, "refit": refit, "onestep": onestep, "dirderiv": dirderiv}[a.phase](a)


if __name__ == "__main__":
    main()
