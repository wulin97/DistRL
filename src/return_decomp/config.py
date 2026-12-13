from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional


CriticVariant = Literal["mse", "mse_clip", "huber", "cat_huber", "cat_brier", "mean_ce", "hl_gauss", "c51", "p1_ce_aux", "p1_huber_aux", "p2_split",
                        "split_brier_head_ce_trunk", "split_ce_head_brier_trunk", "p1_brier_aux"]
# 标量 Huber 主头 + 共享主干上的辅助头；值为辅助损失类型
AUX_VARIANTS = {"p1_ce_aux": "ce", "p1_huber_aux": "huber", "p1_brier_aux": "brier"}
SPLIT_VARIANTS = {"split_brier_head_ce_trunk": ("brier", "ce"), "split_ce_head_brier_trunk": ("ce", "brier")}


@dataclass
class TrainConfig:
    """One matched TD3 protocol; ``critic_variant`` is the main intervention."""

    critic_variant: CriticVariant = "mse"
    env_id: str = "dm_control/dog-run-v0"
    seed: int = 0
    total_timesteps: int = 1_000_000
    num_envs: int = 8
    cuda: bool = True
    torch_deterministic: bool = True

    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    # 附录 G.1(a)：critic 优化器；actor 始终用 Adam。SGD 不带动量，与固定数据探针一致。
    critic_optimizer: Literal["adam", "sgd"] = "adam"
    buffer_size: int = 1_000_000
    batch_size: int = 256
    gamma: float = 0.975
    tau: float = 0.0025
    n_step: int = 3
    learning_starts: int = 25_000
    policy_frequency: int = 2
    policy_noise: float = 0.0
    noise_clip: float = 0.5
    exploration_noise: float = 0.1
    # 附录 G.2：写入 replay 的 reward 乘以该系数；评估与训练日志中的回报保持原始单位。
    # 联合缩放时需同时把 v_min / v_max 乘以同一系数（命令行显式给出）。
    reward_scale: float = 1.0
    # 分支训练：从已有 checkpoint 加载 actor / critics / 目标网络后继续训练（replay 与优化器状态从零开始）。
    # 预采集阶段（learning_starts 之前）用加载的 actor 加探索噪声，而不是随机动作。
    init_checkpoint: str = ""
    # actor 读数温度（只用于 categorical critic）：actor 从 softmax(logits / T) 的期望求梯度，critic 训练与目标不变。
    # T=1 即原设定；T>1 使 F(p) 不随预测分布坍缩而趋零（Cat-Huber 坍缩检验）。
    actor_readout_temperature: float = 1.0

    hidden_dim: int = 256
    layer_norm: bool = True
    huber_beta: float = 0.3
    auxiliary_loss_weight: float = 1.0
    hl_gauss_sigma_bins: float = 0.75
    num_atoms: int = 51
    v_min: float = -10.0
    v_max: float = 30.0

    eval_frequency: int = 100_000
    eval_episodes: int = 10
    log_frequency: int = 100
    save_frequency: int = 100_000
    save_model: bool = False
    save_physics_state: bool = False
    capture_video: bool = False
    output_dir: Path = Path("outputs")

    experiment_stage: str = "development"
    track: bool = False
    wandb_project_name: str = "return-distribution-decomposition"
    wandb_entity: Optional[str] = None

    @property
    def categorical(self) -> bool:
        return self.critic_variant in {"cat_huber", "cat_brier", "mean_ce", "hl_gauss", "c51", "p2_split",
                                       "split_brier_head_ce_trunk", "split_ce_head_brier_trunk"}

    def validate(self) -> None:
        if self.critic_variant not in {"mse", "mse_clip", "huber", "cat_huber", "cat_brier", "mean_ce", "hl_gauss", "c51", "p1_ce_aux", "p1_huber_aux", "p2_split",
                                       "split_brier_head_ce_trunk", "split_ce_head_brier_trunk", "p1_brier_aux"}:
            raise ValueError(f"Unknown critic variant: {self.critic_variant}")
        if self.n_step < 1 or self.num_envs < 1:
            raise ValueError("n_step and num_envs must be positive")
        if self.num_atoms < 2 or self.v_max <= self.v_min:
            raise ValueError("Categorical support requires num_atoms >= 2 and v_max > v_min")
        if self.critic_optimizer not in {"adam", "sgd"}:
            raise ValueError("critic_optimizer must be adam or sgd")
        if self.reward_scale <= 0:
            raise ValueError("reward_scale must be positive")
        if self.huber_beta <= 0:
            raise ValueError("huber_beta must be positive")
        if self.auxiliary_loss_weight <= 0:
            raise ValueError("auxiliary_loss_weight must be positive")
        if self.hl_gauss_sigma_bins <= 0:
            raise ValueError("hl_gauss_sigma_bins must be positive")
        if self.save_physics_state and (not self.save_model or not self.env_id.startswith(("h1", "h1hand"))):
            raise ValueError("save_physics_state requires save_model and a HumanoidBench environment")
