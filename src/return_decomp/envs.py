from __future__ import annotations

from typing import Callable

import gymnasium as gym
import numpy as np
import shimmy  # noqa: F401 - registers dm_control environments
from gymnasium.wrappers import FlattenObservation, TransformObservation, TransformReward


def register_optional_environments(env_id: str) -> None:
    if env_id.startswith(("h1", "h1hand")):
        try:
            import humanoid_bench  # noqa: F401
        except ImportError as exc:
            raise ImportError("HumanoidBench environment requested; install humanoid-bench first") from exc


def make_env(
    env_id: str,
    seed: int,
    index: int,
    capture_video: bool,
    video_dir: str,
    evaluation: bool = False,
) -> Callable[[], gym.Env]:
    def thunk() -> gym.Env:
        register_optional_environments(env_id)
        render_mode = "rgb_array" if capture_video and index == 0 else None
        env = gym.make(env_id, **({"render_mode": render_mode} if render_mode else {}))
        if env_id.startswith("dm_control/"):
            env = FlattenObservation(env)
            env = TransformObservation(env, lambda obs: obs.astype(np.float32))
            env = TransformReward(env, lambda reward: np.float32(reward))
        if capture_video and index == 0:
            env = gym.wrappers.RecordVideo(env, video_dir)
        if not evaluation:
            env = gym.wrappers.RecordEpisodeStatistics(env)
        env.action_space.seed(seed)
        return env

    return thunk
