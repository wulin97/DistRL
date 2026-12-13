from __future__ import annotations

import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from torch import nn, optim
from torch.utils.tensorboard import SummaryWriter

from .config import AUX_VARIANTS, SPLIT_VARIANTS, TrainConfig
from .envs import make_env
from .gradient_paths import p1_losses, p2_losses, split_losses
from .losses import huber_loss, mse_loss, output_gradient_clipped_mse_loss
from .models import Actor, AuxiliaryScalarCritic, CategoricalCritic, ScalarCritic
from .replay import NStepReplayBuffer
from .targets import (
    categorical_brier_loss,
    categorical_cross_entropy,
    encode_scalar_target,
    encode_hl_gauss_target,
    project_c51_target,
    scalar_bellman_target,
    select_twin_by_expectation,
)


def _critic(config: TrainConfig, observation_space, action_space):
    if config.critic_variant in AUX_VARIANTS:
        return AuxiliaryScalarCritic(
            observation_space, action_space, config.num_atoms, config.v_min,
            config.v_max, config.hidden_dim, config.layer_norm,
        )
    if config.categorical:
        return CategoricalCritic(
            observation_space,
            action_space,
            config.num_atoms,
            config.v_min,
            config.v_max,
            config.hidden_dim,
            config.layer_norm,
        )
    return ScalarCritic(observation_space, action_space, config.hidden_dim, config.layer_norm)


def _soft_update(source: nn.Module, target: nn.Module, tau: float) -> None:
    for parameter, target_parameter in zip(source.parameters(), target.parameters()):
        target_parameter.data.lerp_(parameter.data, tau)


def _gradient_norm(parameters) -> torch.Tensor:
    gradients = [parameter.grad.detach().norm(2) for parameter in parameters if parameter.grad is not None]
    if not gradients:
        return torch.zeros(())
    return torch.stack(gradients).norm(2)


def _evaluate(env, actor: Actor, device: torch.device, episodes: int) -> tuple[float, float]:
    returns = []
    observation, _ = env.reset()
    episode_return = 0.0
    while len(returns) < episodes:
        with torch.no_grad():
            action = actor(torch.as_tensor(observation, device=device, dtype=torch.float32)).cpu().numpy()
        observation, reward, terminated, truncated, _ = env.step(action)
        episode_return += float(reward[0])
        if terminated[0] or truncated[0]:
            returns.append(episode_return)
            episode_return = 0.0
            observation, _ = env.reset()
    return float(np.mean(returns)), float(np.std(returns))


def _capture_physics_states(envs, observations: np.ndarray, step: int) -> dict:
    """Capture the current MuJoCo state of each training environment without stepping it."""
    import mujoco

    state_spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
    snapshots = []
    for index, env in enumerate(envs.envs):
        raw = env.unwrapped
        state = np.empty(mujoco.mj_stateSize(raw.model, state_spec), dtype=np.float64)
        mujoco.mj_getState(raw.model, raw.data, state, state_spec)
        wrapper = env
        elapsed_steps = None
        while wrapper is not raw:
            if hasattr(wrapper, "_elapsed_steps"):
                elapsed_steps = int(wrapper._elapsed_steps)
                break
            wrapper = wrapper.env
        snapshots.append({
            "env_index": index,
            "elapsed_steps": elapsed_steps,
            "physics_state": torch.from_numpy(state.copy()),
            "observation": torch.from_numpy(observations[index].copy()),
        })
    return {"step": step, "state_spec": "mjSTATE_FULLPHYSICS", "snapshots": snapshots}


def _categorical_target(config, data, critic1_target, critic2_target, next_actions):
    probabilities1 = critic1_target.probabilities(data.next_observations, next_actions)
    probabilities2 = critic2_target.probabilities(data.next_observations, next_actions)
    selected_probabilities, selected_expectation = select_twin_by_expectation(
        probabilities1, probabilities2, critic1_target.support
    )
    scalar_target = scalar_bellman_target(data.rewards, data.discounts, selected_expectation)

    if config.critic_variant == "cat_huber":
        return None, scalar_target, None
    if config.critic_variant in {"cat_brier", "mean_ce", "p2_split", *SPLIT_VARIANTS}:
        target_distribution = encode_scalar_target(scalar_target, critic1_target.support)
        return target_distribution, scalar_target, None
    if config.critic_variant == "hl_gauss":
        target_distribution = encode_hl_gauss_target(
            scalar_target, critic1_target.support, config.hl_gauss_sigma_bins
        )
        return target_distribution, scalar_target, None

    target_distribution = project_c51_target(
        selected_probabilities,
        data.rewards,
        torch.zeros_like(data.rewards),
        data.discounts,
        critic1_target.support,
    )
    return target_distribution, scalar_target, selected_probabilities


def train(config: TrainConfig) -> Path:
    config.validate()
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.backends.cudnn.deterministic = config.torch_deterministic
    device = torch.device("cuda" if config.cuda and torch.cuda.is_available() else "cpu")

    timestamp = int(time.time())
    safe_env = config.env_id.replace("/", "_")
    run_name = (
        f"{config.experiment_stage}__{safe_env}__{config.critic_variant}"
        f"__seed{config.seed}__{timestamp}"
    )
    run_dir = config.output_dir / "runs" / run_name
    checkpoint_dir = config.output_dir / "checkpoints" / run_name
    video_dir = config.output_dir / "videos" / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    if config.save_model:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    serializable_config = asdict(config)
    serializable_config["output_dir"] = str(config.output_dir)
    (run_dir / "config.json").write_text(json.dumps(serializable_config, indent=2), encoding="utf-8")
    writer = SummaryWriter(str(run_dir))
    writer.add_text("protocol/config", json.dumps(serializable_config, indent=2))

    wandb_run = None
    if config.track:
        import wandb

        wandb_run = wandb.init(
            project=config.wandb_project_name,
            entity=config.wandb_entity,
            sync_tensorboard=True,
            config=serializable_config,
            name=run_name,
            group=f"{config.experiment_stage}__{safe_env}",
            job_type=config.critic_variant,
            tags=[config.experiment_stage, safe_env, config.critic_variant],
            save_code=True,
        )

    envs = gym.vector.SyncVectorEnv(
        [
            make_env(config.env_id, config.seed + i, i, config.capture_video, str(video_dir))
            for i in range(config.num_envs)
        ]
    )
    evaluation_env = gym.vector.SyncVectorEnv(
        [make_env(config.env_id, config.seed + 10_000, 0, False, str(video_dir), evaluation=True)]
    )
    if not isinstance(envs.single_action_space, gym.spaces.Box):
        raise TypeError("Only continuous action spaces are supported")

    actor = Actor(envs.single_observation_space, envs.single_action_space, config.hidden_dim).to(device)
    target_actor = Actor(envs.single_observation_space, envs.single_action_space, config.hidden_dim).to(device)
    critics = [_critic(config, envs.single_observation_space, envs.single_action_space).to(device) for _ in range(2)]
    target_critics = [
        _critic(config, envs.single_observation_space, envs.single_action_space).to(device) for _ in range(2)
    ]
    target_actor.load_state_dict(actor.state_dict())
    for critic, target_critic in zip(critics, target_critics):
        target_critic.load_state_dict(critic.state_dict())
    if config.init_checkpoint:
        blob = torch.load(config.init_checkpoint, map_location=device, weights_only=True)
        actor.load_state_dict(blob["actor"])
        target_actor.load_state_dict(blob.get("target_actor", blob["actor"]))
        for index, (critic, target_critic) in enumerate(zip(critics, target_critics), start=1):
            critic.load_state_dict(blob[f"critic{index}"])
            target_critic.load_state_dict(blob.get(f"target_critic{index}", blob[f"critic{index}"]))

    actor_optimizer = optim.Adam(actor.parameters(), lr=config.actor_lr)
    critic_parameters = list(critics[0].parameters()) + list(critics[1].parameters())
    if config.critic_optimizer == "sgd":
        critic_optimizer = optim.SGD(critic_parameters, lr=config.critic_lr)
    else:
        critic_optimizer = optim.Adam(critic_parameters, lr=config.critic_lr)
    envs.single_observation_space.dtype = np.float32
    replay = NStepReplayBuffer(
        config.buffer_size,
        envs.single_observation_space,
        envs.single_action_space,
        device,
        config.num_envs,
        config.n_step,
        config.gamma,
    )

    observation, _ = envs.reset(seed=config.seed)
    observation = observation.astype(np.float32)
    started_at = time.time()
    actor_loss = torch.tensor(float("nan"))
    clipped_output_elements = 0
    output_elements = 0
    current_output_clip_fraction = 0.0

    try:
        for step in range(config.total_timesteps):
            if step < config.learning_starts and not config.init_checkpoint:
                actions = np.asarray([envs.single_action_space.sample() for _ in range(config.num_envs)])
            else:
                with torch.no_grad():
                    actions_tensor = actor(torch.as_tensor(observation, device=device))
                    actions_tensor += torch.randn_like(actions_tensor) * actor.action_scale * config.exploration_noise
                    actions = actions_tensor.cpu().numpy().clip(
                        envs.single_action_space.low, envs.single_action_space.high
                    )

            next_observation, rewards, terminations, truncations, infos = envs.step(actions)
            next_observation = next_observation.astype(np.float32)
            real_next_observation = next_observation.copy()
            for index, truncated in enumerate(truncations):
                if truncated and "final_observation" in infos:
                    real_next_observation[index] = infos["final_observation"][index].astype(np.float32)
            # reward_scale 只作用于 critic 学习的 replay；episodic_return 与评估保持原始单位。
            replay.add(observation, real_next_observation, actions, rewards * config.reward_scale, terminations, truncations)
            observation = next_observation

            if "final_info" in infos:
                for info in infos["final_info"]:
                    if info is not None:
                        writer.add_scalar("train/episodic_return", info["episode"]["r"], step)
                        writer.add_scalar("train/episodic_length", info["episode"]["l"], step)

            if step <= config.learning_starts:
                continue

            data = replay.sample(config.batch_size)
            with torch.no_grad():
                next_actions = target_actor(data.next_observations)
                noise = (torch.randn_like(next_actions) * config.policy_noise).clamp(
                    -config.noise_clip, config.noise_clip
                ) * target_actor.action_scale
                next_actions = (next_actions + noise).clamp(
                    torch.as_tensor(envs.single_action_space.low, device=device),
                    torch.as_tensor(envs.single_action_space.high, device=device),
                )

                if config.categorical:
                    target_distribution, scalar_target, selected_bootstrap_probabilities = _categorical_target(
                        config, data, target_critics[0], target_critics[1], next_actions
                    )
                else:
                    next_q = torch.minimum(
                        target_critics[0].q_value(data.next_observations, next_actions),
                        target_critics[1].q_value(data.next_observations, next_actions),
                    ).flatten()
                    scalar_target = scalar_bellman_target(data.rewards, data.discounts, next_q)

            if config.critic_variant in AUX_VARIANTS:
                components = [
                    p1_losses(critic, data.observations, data.actions, scalar_target,
                              config.huber_beta, config.auxiliary_loss_weight,
                              AUX_VARIANTS[config.critic_variant])
                    for critic in critics
                ]
                critic_losses = [main + auxiliary for main, auxiliary, _ in components]
                q_values = [q for _, _, q in components]
            elif config.critic_variant == "p2_split":
                components = [
                    p2_losses(critic, data.observations, data.actions, scalar_target,
                              target_distribution, config.huber_beta)
                    for critic in critics
                ]
                critic_losses = [ce + regression for ce, regression, _ in components]
                q_values = [q for _, _, q in components]
            elif config.critic_variant in SPLIT_VARIANTS:
                head_loss, trunk_loss = SPLIT_VARIANTS[config.critic_variant]
                components = [
                    split_losses(critic, data.observations, data.actions, target_distribution, head_loss, trunk_loss)
                    for critic in critics
                ]
                critic_losses = [head + trunk for head, trunk, _ in components]
                q_values = [q for _, _, q in components]
            elif config.critic_variant == "cat_huber":
                q_values = [critic.q_value(data.observations, data.actions).flatten() for critic in critics]
                critic_losses = [huber_loss(q_value, scalar_target, config.huber_beta) for q_value in q_values]
            elif config.critic_variant == "cat_brier":
                critic_losses = [
                    categorical_brier_loss(critic(data.observations, data.actions), target_distribution)
                    for critic in critics
                ]
                q_values = [critic.q_value(data.observations, data.actions).flatten() for critic in critics]
            elif config.categorical:
                critic_losses = [
                    categorical_cross_entropy(critic(data.observations, data.actions), target_distribution)
                    for critic in critics
                ]
                q_values = [critic.q_value(data.observations, data.actions).flatten() for critic in critics]
            else:
                q_values = [critic.q_value(data.observations, data.actions).flatten() for critic in critics]
                if config.critic_variant == "huber":
                    critic_losses = [huber_loss(q_value, scalar_target, config.huber_beta) for q_value in q_values]
                elif config.critic_variant == "mse_clip":
                    critic_losses = [
                        output_gradient_clipped_mse_loss(q_value, scalar_target, config.huber_beta)
                        for q_value in q_values
                    ]
                    clip_mask = torch.cat([(q_value - scalar_target).detach().abs() for q_value in q_values]) > config.huber_beta
                    clipped_output_elements += int(clip_mask.sum().item())
                    output_elements += clip_mask.numel()
                    current_output_clip_fraction = clip_mask.float().mean().item()
                else:
                    critic_losses = [mse_loss(q_value, scalar_target) for q_value in q_values]

            critic_loss = sum(critic_losses)
            critic_optimizer.zero_grad()
            critic_loss.backward()
            critic_grad_norm = _gradient_norm(critic_parameters)
            critic_optimizer.step()

            if step % config.policy_frequency == 0:
                policy_actions = actor(data.observations)
                if config.categorical and config.actor_readout_temperature != 1.0:
                    readout = torch.softmax(critics[0](data.observations, policy_actions) / config.actor_readout_temperature, dim=1)
                    actor_loss = -(readout * critics[0].support).sum(dim=1).mean()
                else:
                    actor_loss = -critics[0].q_value(data.observations, policy_actions).mean()
                actor_optimizer.zero_grad()
                actor_loss.backward()
                actor_optimizer.step()
                _soft_update(actor, target_actor, config.tau)
                for critic, target_critic in zip(critics, target_critics):
                    _soft_update(critic, target_critic, config.tau)

            if step % config.log_frequency == 0:
                writer.add_scalar("loss/critic", critic_loss.item() / 2.0, step)
                writer.add_scalar("loss/actor", actor_loss.item(), step)
                writer.add_scalar("critic/q1_mean", q_values[0].mean().item(), step)
                writer.add_scalar("critic/q2_mean", q_values[1].mean().item(), step)
                writer.add_scalar("critic/q1_abs_target_error", (q_values[0] - scalar_target).abs().mean().item(), step)
                writer.add_scalar("critic/q2_abs_target_error", (q_values[1] - scalar_target).abs().mean().item(), step)
                writer.add_scalar("critic/grad_norm", critic_grad_norm.item(), step)
                if config.categorical and step % (10 * config.log_frequency) == 0:
                    # 诊断：actor 动作处 critic 预测分布的熵（T=1）与 actor 读到的动作梯度范数
                    with torch.no_grad():
                        probs = torch.softmax(critics[0](data.observations, actor(data.observations)), dim=1)
                        writer.add_scalar("diag/policy_action_entropy",
                                          (-(probs * probs.clamp_min(1e-12).log()).sum(1)).mean().item(), step)
                    diag_actions = actor(data.observations).detach().requires_grad_(True)
                    diag_logits = critics[0](data.observations, diag_actions)
                    if config.actor_readout_temperature != 1.0:
                        diag_logits = diag_logits / config.actor_readout_temperature
                    diag_q = (torch.softmax(diag_logits, dim=1) * critics[0].support).sum()
                    diag_grad = torch.autograd.grad(diag_q, diag_actions)[0]
                    writer.add_scalar("diag/actor_readout_action_grad_norm", diag_grad.norm(dim=1).mean().item(), step)
                writer.add_scalar("target/scalar_mean", scalar_target.mean().item(), step)
                writer.add_scalar("target/scalar_std", scalar_target.std(unbiased=False).item(), step)
                writer.add_scalar("system/sps", int(step / max(time.time() - started_at, 1e-9)), step)
                writer.add_scalar("system/transitions", step * config.num_envs, step)

                if config.critic_variant == "mse_clip":
                    writer.add_scalar("critic/output_clip_fraction", current_output_clip_fraction, step)
                    writer.add_scalar(
                        "critic/output_clip_fraction_cumulative",
                        clipped_output_elements / max(output_elements, 1),
                        step,
                    )

                if config.categorical and target_distribution is not None:
                    with torch.no_grad():
                        support = critics[0].support
                        predicted_probabilities = critics[0].probabilities(data.observations, data.actions)
                        prediction_entropy = -(predicted_probabilities * predicted_probabilities.clamp_min(1e-8).log()).sum(dim=1)
                        projected_mean = (target_distribution * support).sum(dim=1)
                        projected_variance = (
                            target_distribution * (support.unsqueeze(0) - projected_mean.unsqueeze(1)).square()
                        ).sum(dim=1)
                        below_support = (scalar_target <= support[0]).float().mean()
                        above_support = (scalar_target >= support[-1]).float().mean()

                    writer.add_scalar("categorical/prediction_entropy", prediction_entropy.mean().item(), step)
                    writer.add_scalar("categorical/target_variance", projected_variance.mean().item(), step)
                    writer.add_scalar("categorical/projection_mean_bias", (projected_mean - scalar_target).mean().item(), step)
                    writer.add_scalar("support/scalar_below_fraction", below_support.item(), step)
                    writer.add_scalar("support/scalar_above_fraction", above_support.item(), step)

                    if config.critic_variant == "c51":
                        with torch.no_grad():
                            transformed_atoms = data.rewards.flatten().unsqueeze(1) + (
                                data.discounts.flatten().unsqueeze(1) * support.unsqueeze(0)
                            )
                            lower_mass = (
                                selected_bootstrap_probabilities * (transformed_atoms <= support[0]).float()
                            ).sum(dim=1)
                            upper_mass = (
                                selected_bootstrap_probabilities * (transformed_atoms >= support[-1]).float()
                            ).sum(dim=1)
                            bootstrap_mean = (selected_bootstrap_probabilities * support).sum(dim=1)
                            bootstrap_variance = (
                                selected_bootstrap_probabilities
                                * (support.unsqueeze(0) - bootstrap_mean.unsqueeze(1)).square()
                            ).sum(dim=1)

                        writer.add_scalar("support/c51_lower_clipped_mass", lower_mass.mean().item(), step)
                        writer.add_scalar("support/c51_upper_clipped_mass", upper_mass.mean().item(), step)
                        writer.add_scalar("categorical/c51_bootstrap_variance", bootstrap_variance.mean().item(), step)

            if config.eval_frequency and step > 0 and step % config.eval_frequency == 0:
                mean_return, std_return = _evaluate(evaluation_env, actor, device, config.eval_episodes)
                writer.add_scalar("eval/mean_return", mean_return, step)
                writer.add_scalar("eval/std_return", std_return, step)

            if config.save_model and step > 0 and step % config.save_frequency == 0:
                checkpoint = {
                        "step": step,
                        "config": serializable_config,
                        "actor": actor.state_dict(),
                        "critic1": critics[0].state_dict(),
                        "critic2": critics[1].state_dict(),
                        "target_actor": target_actor.state_dict(),
                        "target_critic1": target_critics[0].state_dict(),
                        "target_critic2": target_critics[1].state_dict(),
                    }
                if config.save_physics_state:
                    checkpoint["physics_states"] = _capture_physics_states(envs, observation, step)
                torch.save(checkpoint, checkpoint_dir / f"step_{step:09d}.pt")

        # range(total_timesteps) 的最后一步是 total_timesteps - 1；循环结束后
        # 显式记录预算终点，避免只留下 900k 而缺少 1M 的最终评估。
        if config.eval_frequency:
            mean_return, std_return = _evaluate(evaluation_env, actor, device, config.eval_episodes)
            writer.add_scalar("eval/mean_return", mean_return, config.total_timesteps)
            writer.add_scalar("eval/std_return", std_return, config.total_timesteps)

        if config.save_model:
            checkpoint = {
                    "step": config.total_timesteps,
                    "config": serializable_config,
                    "actor": actor.state_dict(),
                    "critic1": critics[0].state_dict(),
                    "critic2": critics[1].state_dict(),
                    "target_actor": target_actor.state_dict(),
                    "target_critic1": target_critics[0].state_dict(),
                    "target_critic2": target_critics[1].state_dict(),
                }
            if config.save_physics_state:
                checkpoint["physics_states"] = _capture_physics_states(envs, observation, config.total_timesteps)
            torch.save(checkpoint, checkpoint_dir / f"step_{config.total_timesteps:09d}.pt")
    finally:
        envs.close()
        evaluation_env.close()
        writer.close()
        if wandb_run is not None:
            wandb_run.finish()

    return run_dir
