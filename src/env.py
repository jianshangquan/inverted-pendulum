from __future__ import annotations

import mujoco
import numpy as np

from config import (
    ANGLE_SCALE,
    ANGULAR_VELOCITY_SCALE,
    FORCE_LIMIT,
    MAX_EPISODE_STEPS,
    MODEL_PATH,
    POSITION_SCALE,
    TERMINATION_ANGLE,
    TERMINATION_POSITION,
    VELOCITY_SCALE,
)


class CartPoleEnv:
    def __init__(self) -> None:
        self.model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
        self.data = mujoco.MjData(self.model)
        self.step_count = 0
        self.max_episode_steps = MAX_EPISODE_STEPS

    def reset(self) -> np.ndarray:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0] = np.random.uniform(-0.05, 0.05)
        self.data.qpos[1] = np.random.uniform(-0.10, 0.10)
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.step_count = 0
        return self.get_observation()

    def get_observation(self) -> np.ndarray:
        x = self.data.qpos[0]
        angle = self.data.qpos[1]
        x_velocity = self.data.qvel[0]
        angular_velocity = self.data.qvel[1]
        return np.array(
            [
                x / POSITION_SCALE,
                x_velocity / VELOCITY_SCALE,
                angle / ANGLE_SCALE,
                angular_velocity / ANGULAR_VELOCITY_SCALE,
            ],
            dtype=np.float32,
        )

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, float]]:
        force = float(action[0]) * FORCE_LIMIT
        self.data.ctrl[0] = force
        mujoco.mj_step(self.model, self.data)
        self.step_count += 1

        obs = self.get_observation()

        x = float(self.data.qpos[0])
        angle = float(self.data.qpos[1])
        x_velocity = float(self.data.qvel[0])
        angular_velocity = float(self.data.qvel[1])

        reward = (
            1.0
            - 1.0 * angle**2
            - 0.1 * x**2
            - 0.01 * x_velocity**2
            - 0.01 * angular_velocity**2
            - 0.001 * force**2
        )

        terminated = abs(angle) > TERMINATION_ANGLE or abs(x) > TERMINATION_POSITION
        truncated = self.step_count >= self.max_episode_steps

        return obs, float(reward), terminated, truncated, {}

    def close(self) -> None:
        return None
