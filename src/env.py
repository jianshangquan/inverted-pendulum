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

    def reset(self, pole_angle: float | None = None) -> None:
        """Start a new episode. Call get_observation() for the starting state."""
        self._clear_simulation()
        starting_pole_angle = self._resolve_starting_pole_angle(pole_angle)
        self._set_starting_pose(starting_pole_angle)
        self._refresh_derived_state()
        self._begin_episode(starting_pole_angle)

    def _clear_simulation(self) -> None:
        """Wipe the MuJoCo state back to the model defaults."""
        mujoco.mj_resetData(self.model, self.data)

    def _resolve_starting_pole_angle(self, pole_angle: float | None) -> float:
        """Choose the pole angle for this episode. Default is hanging down."""
        if pole_angle is not None:
            return float(pole_angle)
        return float(np.pi + np.random.uniform(-DOWNWARD_ANGLE_NOISE, DOWNWARD_ANGLE_NOISE))

    def _set_starting_pose(self, pole_angle: float) -> None:
        """Place the cart and pole, then zero joint velocities."""
        self.data.qpos[0] = np.random.uniform(-0.05, 0.05)
        self.data.qpos[1] = pole_angle
        self.data.qvel[:] = 0.0

    def _refresh_derived_state(self) -> None:
        """Recompute kinematics from the current joint positions."""
        mujoco.mj_forward(self.model, self.data)

    def _begin_episode(self, pole_angle: float) -> None:
        """Reset episode counters and whether the pole already starts near upright."""
        self.step_count = 0
        self.caught = abs(wrap(float(pole_angle))) < UPRIGHT_CATCH_ANGLE

    def get_observation(self) -> np.ndarray:
        cart_position = self.data.qpos[0]
        pole_angle = self.data.qpos[1]
        cart_velocity = self.data.qvel[0]
        pole_angular_velocity = self.data.qvel[1]
        return np.array(
            [
                cart_position / POSITION_SCALE,
                cart_velocity / VELOCITY_SCALE,
                np.sin(pole_angle),
                np.cos(pole_angle),
                pole_angular_velocity / ANGULAR_VELOCITY_SCALE,
            ],
            dtype=np.float32,
        )

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, float]]:
        force_command = float(np.clip(float(np.asarray(action).reshape(-1)[0]), -1.0, 1.0))
        applied_force = force_command * self.force_limit
        self.data.ctrl[0] = applied_force
        for _ in range(SUBSTEPS):
            mujoco.mj_step(self.model, self.data)
        self.step_count += 1

        observation = self.get_observation()

        cart_position = float(self.data.qpos[0])
        raw_pole_angle = float(self.data.qpos[1])
        cart_velocity = float(self.data.qvel[0])
        pole_angular_velocity = float(self.data.qvel[1])

        wrapped_pole_angle = wrap(raw_pole_angle)
        swing_up_score = float(np.cos(wrapped_pole_angle))
        slow_motion_bonus = float(
            np.exp(-0.5 * (pole_angular_velocity / SWING_UP_RATE_SCALE) ** 2)
        )
        upright_hold_bonus = (
            slow_motion_bonus if abs(wrapped_pole_angle) < HOLD_BONUS_ANGLE else 0.0
        )
        reward = (
            swing_up_score
            + HOLD_BONUS_WEIGHT * upright_hold_bonus
            - 0.05 * cart_position**2
            - 0.01 * cart_velocity**2
            - 0.001 * force_command**2
        )

        if abs(wrapped_pole_angle) < UPRIGHT_CATCH_ANGLE:
            self.caught = True

        terminated = abs(cart_position) > TERMINATION_POSITION or (
            self.caught and abs(wrapped_pole_angle) > FALL_ANGLE
        )
        truncated = self.step_count >= self.max_episode_steps

        return (
            observation,
            float(reward),
            terminated,
            truncated,
            {"upright": float(abs(wrapped_pole_angle) < HOLD_BONUS_ANGLE)},
        )

    def close(self) -> None:
        return None
