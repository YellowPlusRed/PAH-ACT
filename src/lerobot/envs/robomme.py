"""Gymnasium adapter for the RoboMME memory-manipulation benchmark."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class RoboMMEGymEnv(gym.Env):
    """Wrap one fixed RoboMME benchmark episode for LeRobot evaluation."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 10}

    def __init__(
        self,
        task: str = "PickXtimes",
        action_space_type: str = "joint_angle",
        dataset: str = "test",
        episode_idx: int = 0,
        max_steps: int = 300,
        front_camera_name: str = "camera1",
        wrist_camera_name: str = "camera2",
    ):
        super().__init__()
        from robomme.env_record_wrapper import BenchmarkEnvBuilder

        self.task = task
        self.task_description = task
        self._episode_idx = episode_idx
        self._max_steps = max_steps
        self._max_episode_steps = max_steps
        self._front_camera_name = front_camera_name
        self._wrist_camera_name = wrist_camera_name
        self._builder = BenchmarkEnvBuilder(
            env_id=task,
            dataset=dataset,
            action_space=action_space_type,
            gui_render=False,
            max_steps=max_steps,
        )
        self._env = None
        self._last_raw_obs: dict | None = None

        action_dim = 8 if action_space_type == "joint_angle" else 7
        self.action_space = spaces.Box(-np.inf, np.inf, shape=(action_dim,), dtype=np.float32)
        self.observation_space = spaces.Dict(
            {
                "pixels": spaces.Dict(
                    {
                        front_camera_name: spaces.Box(0, 255, shape=(256, 256, 3), dtype=np.uint8),
                        wrist_camera_name: spaces.Box(0, 255, shape=(256, 256, 3), dtype=np.uint8),
                    }
                ),
                "agent_pos": spaces.Box(-np.inf, np.inf, shape=(8,), dtype=np.float32),
            }
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.close()
        self._env = self._builder.make_env_for_episode(
            episode_idx=self._episode_idx,
            max_steps=self._max_steps,
        )
        obs, info = self._env.reset()
        self._last_raw_obs = obs
        task_goal = info.get("task_goal")
        if isinstance(task_goal, (list, tuple)):
            task_goal = task_goal[0] if task_goal else ""
        self.task_description = str(task_goal or self.task)
        return self._convert_obs(obs), self._convert_info(info)

    def step(self, action):
        if self._env is None:
            raise RuntimeError("RoboMME environment must be reset before stepping.")
        obs, reward, terminated, truncated, info = self._env.step(action)
        self._last_raw_obs = obs
        converted_info = self._convert_info(info)
        converted_info["is_success"] = info.get("status", "ongoing") == "success"
        return (
            self._convert_obs(obs),
            float(reward),
            bool(np.asarray(terminated).item()),
            bool(np.asarray(truncated).item()),
            converted_info,
        )

    def render(self) -> np.ndarray:
        if self._last_raw_obs is None:
            return np.zeros((256, 256, 3), dtype=np.uint8)
        return self._last(self._last_raw_obs["front_rgb_list"], np.uint8)

    def close(self):
        if self._env is not None:
            try:
                self._env.close()
            finally:
                self._env = None
        self._last_raw_obs = None

    @staticmethod
    def _last(value, dtype):
        value = value[-1] if isinstance(value, list) else value
        return np.asarray(value, dtype=dtype)

    def _convert_obs(self, obs: dict) -> dict:
        joint = self._last(obs["joint_state_list"], np.float32).reshape(-1)[:7]
        gripper = self._last(obs["gripper_state_list"], np.float32).reshape(-1)[:1]
        return {
            "pixels": {
                self._front_camera_name: self._last(obs["front_rgb_list"], np.uint8),
                self._wrist_camera_name: self._last(obs["wrist_rgb_list"], np.uint8),
            },
            "agent_pos": np.concatenate([joint, gripper]),
        }

    @staticmethod
    def _convert_info(info: dict) -> dict:
        return {"status": info.get("status", "ongoing"), "task_goal": info.get("task_goal", "")}


def _make_env_fns(
    *,
    task: str,
    n_envs: int,
    action_space_type: str,
    dataset: str,
    episode_length: int,
    task_id: int,
    front_camera_name: str,
    wrist_camera_name: str,
) -> list[Callable[[], RoboMMEGymEnv]]:
    def _make_one(episode_index: int) -> RoboMMEGymEnv:
        return RoboMMEGymEnv(
            task=task,
            action_space_type=action_space_type,
            dataset=dataset,
            episode_idx=episode_index,
            max_steps=episode_length,
            front_camera_name=front_camera_name,
            wrist_camera_name=wrist_camera_name,
        )

    return [partial(_make_one, task_id + offset) for offset in range(n_envs)]


def create_robomme_envs(
    task: str,
    n_envs: int = 1,
    action_space_type: str = "joint_angle",
    dataset: str = "test",
    episode_length: int = 300,
    task_ids: list[int] | None = None,
    front_camera_name: str = "camera1",
    wrist_camera_name: str = "camera2",
    env_cls: Callable[[Sequence[Callable[[], Any]]], Any] | None = None,
) -> dict[str, dict[int, gym.vector.VectorEnv]]:
    if env_cls is None:
        raise ValueError("env_cls is required")
    if env_cls is gym.vector.AsyncVectorEnv:
        raise ValueError("RoboMME evaluation currently requires --eval.use_async_envs=false")
    if n_envs < 1:
        raise ValueError("n_envs must be positive")
    task_ids = [0] if task_ids is None else task_ids

    result: dict[str, dict[int, gym.vector.VectorEnv]] = {}
    for task_name in (name.strip() for name in task.split(",") if name.strip()):
        result[task_name] = {}
        for task_id in task_ids:
            fns = _make_env_fns(
                task=task_name,
                n_envs=n_envs,
                action_space_type=action_space_type,
                dataset=dataset,
                episode_length=episode_length,
                task_id=task_id,
                front_camera_name=front_camera_name,
                wrist_camera_name=wrist_camera_name,
            )
            result[task_name][task_id] = env_cls(fns)
    return result
