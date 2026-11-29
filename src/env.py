from __future__ import annotations

import mujoco
import numpy as np

from config import (
    ANGULAR_VELOCITY_SCALE,
    DOWNWARD_ANGLE_NOISE,
    FALL_ANGLE,
    FORCE_LIMIT,
    HOLD_BONUS_ANGLE,
    HOLD_BONUS_WEIGHT,
    MAX_EPISODE_STEPS,
    MODEL_PATH,
    PHYSICS_TIMESTEP,
    POSITION_SCALE,
    SUBSTEPS,
    SWING_UP_RATE_SCALE,
    TERMINATION_POSITION,
    UPRIGHT_CATCH_ANGLE,
    VELOCITY_SCALE,
)


def wrap(angle: float) -> float:
    return float((angle + np.pi) % (2 * np.pi) - np.pi)


class CartPoleEnv:
    def __init__(self) -> None:
        self.model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
        self.data = mujoco.MjData(self.model)
        if abs(float(self.model.opt.timestep) - PHYSICS_TIMESTEP) > 1e-9:
            raise RuntimeError(
                f"model timestep is {self.model.opt.timestep}, expected {PHYSICS_TIMESTEP}"
            )
        self.force_limit = float(self.model.actuator_ctrlrange[0, 1])
        if self.force_limit <= 0:
            self.force_limit = FORCE_LIMIT
        self.step_count = 0
        self.max_episode_steps = MAX_EPISODE_STEPS
        self.caught = False

    def reset(self, pole_angle: float | None = None) -> np.ndarray:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0] = np.random.uniform(-0.05, 0.05)
        if pole_angle is None:
            pole_angle = np.pi + np.random.uniform(-DOWNWARD_ANGLE_NOISE, DOWNWARD_ANGLE_NOISE)
        self.data.qpos[1] = pole_angle
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.step_count = 0
        self.caught = abs(wrap(float(self.data.qpos[1]))) < UPRIGHT_CATCH_ANGLE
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
                np.sin(angle),
                np.cos(angle),
                angular_velocity / ANGULAR_VELOCITY_SCALE,
            ],
            dtype=np.float32,
        )

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, float]]:
        command = float(np.clip(float(np.asarray(action).reshape(-1)[0]), -1.0, 1.0))
        force = command * self.force_limit
        self.data.ctrl[0] = force
        for _ in range(SUBSTEPS):
            mujoco.mj_step(self.model, self.data)
        self.step_count += 1

        obs = self.get_observation()

        x = float(self.data.qpos[0])
        angle = float(self.data.qpos[1])
        x_velocity = float(self.data.qvel[0])
        angular_velocity = float(self.data.qvel[1])

        pole_angle = wrap(angle)
        swing_up_score = float(np.cos(pole_angle))
        slow_bonus = float(np.exp(-0.5 * (angular_velocity / SWING_UP_RATE_SCALE) ** 2))
        hold_bonus = slow_bonus if abs(pole_angle) < HOLD_BONUS_ANGLE else 0.0
        reward = (
            swing_up_score
            + HOLD_BONUS_WEIGHT * hold_bonus
            - 0.05 * x**2
            - 0.01 * x_velocity**2
            - 0.001 * command**2
        )

        if abs(pole_angle) < UPRIGHT_CATCH_ANGLE:
            self.caught = True

        terminated = abs(x) > TERMINATION_POSITION or (self.caught and abs(pole_angle) > FALL_ANGLE)
        truncated = self.step_count >= self.max_episode_steps

        return obs, float(reward), terminated, truncated, {"upright": float(abs(pole_angle) < HOLD_BONUS_ANGLE)}

    def close(self) -> None:
        return None
