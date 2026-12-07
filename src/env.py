from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import mujoco
import numpy as np

from config import (
    DOWNWARD_ANGLE_NOISE,
    FALL_ANGLE,
    FORCE_LIMIT,
    HOLD_BONUS_ANGLE,
    HOLD_BONUS_WEIGHT,
    MAX_EPISODE_STEPS,
    MODEL_PATH,
    PHYSICS_TIMESTEP,
    SUBSTEPS,
    SWING_UP_RATE_SCALE,
    TERMINATION_POSITION,
    UPRIGHT_CATCH_ANGLE,
)
from observation_value import ObservationValue

# MuJoCo functions come from a C++ extension.
# Type checkers sometimes cannot see them, so we bind them explicitly.
_MjStepFn = Callable[[Any, Any], None]
mj_step = cast(_MjStepFn, getattr(mujoco, "mj_step"))
mj_forward = cast(_MjStepFn, getattr(mujoco, "mj_forward"))
mj_resetData = cast(_MjStepFn, getattr(mujoco, "mj_resetData"))


def wrap(angle: float) -> float:
    # Convert any pole angle into the range [-pi, pi].
    # 0 = upright, pi / -pi = hanging downward.
    return float((angle + np.pi) % (2 * np.pi) - np.pi)


class CartPoleEnv:
    # Simple MuJoCo cart-pole environment.
    #
    # Important idea:
    # - apply_action() moves physics forward one control step
    # - get_observation() / calculate_score... / is_terminated() read the result

    def __init__(self) -> None:
        # Load the robot model and create live simulation memory
        self.model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
        self.data = mujoco.MjData(self.model)

        # Make sure XML timestep matches our config
        model_timestep = float(self.model.opt.timestep)
        if abs(model_timestep - PHYSICS_TIMESTEP) > 1e-9:
            raise RuntimeError(
                f"model timestep is {model_timestep}, expected {PHYSICS_TIMESTEP}"
            )

        # Force limit from the XML actuator range (fallback to config)
        self.force_limit = float(self.model.actuator_ctrlrange[0, 1])
        if self.force_limit <= 0:
            self.force_limit = FORCE_LIMIT

        self.step_count = 0
        self.max_episode_steps = MAX_EPISODE_STEPS
        self.caught = False

    def reset(self, pole_angle: float | None = None) -> None:
        # Start a new episode from rest.
        self._clear_simulation()
        starting_pole_angle = self._resolve_starting_pole_angle(pole_angle)
        self._set_starting_pose(starting_pole_angle)
        self._refresh_derived_state()
        self._begin_episode(starting_pole_angle)

    def _clear_simulation(self) -> None:
        mj_resetData(self.model, self.data)

    def _resolve_starting_pole_angle(self, pole_angle: float | None) -> float:
        # Use the caller's angle if given, otherwise start near downward.
        if pole_angle is not None:
            return float(pole_angle)

        noise = np.random.uniform(-DOWNWARD_ANGLE_NOISE, DOWNWARD_ANGLE_NOISE)
        return float(np.pi + noise)

    def _set_starting_pose(self, pole_angle: float) -> None:
        # qpos[0] = cart x position
        # qpos[1] = pole angle
        # qvel[:] = velocities (start from rest)
        self.data.qpos[0] = np.random.uniform(-0.05, 0.05)
        self.data.qpos[1] = pole_angle
        self.data.qvel[:] = 0.0

    def _refresh_derived_state(self) -> None:
        # After we edit qpos/qvel by hand, ask MuJoCo to recompute kinematics.
        mj_forward(self.model, self.data)

    def _begin_episode(self, pole_angle: float) -> None:
        self.step_count = 0
        self.caught = abs(wrap(float(pole_angle))) < UPRIGHT_CATCH_ANGLE

    def get_cart_position(self) -> float:
        return float(self.data.qpos[0])

    def get_raw_pole_angle(self) -> float:
        return float(self.data.qpos[1])

    def get_cart_velocity(self) -> float:
        return float(self.data.qvel[0])

    def get_pole_angular_velocity(self) -> float:
        return float(self.data.qvel[1])

    def get_observation(self) -> ObservationValue:
        return ObservationValue(
            cart_position=self.get_cart_position(),
            pole_angle=self.get_raw_pole_angle(),
            cart_velocity=self.get_cart_velocity(),
            pole_angular_velocity=self.get_pole_angular_velocity(),
        )

    def apply_action(self, action: np.ndarray) -> float:
        # One control step:
        # 1) clip action to [-1, 1]
        # 2) scale to real force in newtons
        # 3) run SUBSTEPS physics updates with that same force
        action_array = np.asarray(action)
        action_scalar = float(action_array.reshape(-1)[0])
        force_command = float(np.clip(action_scalar, -1.0, 1.0))

        applied_force = force_command * self.force_limit
        self.data.ctrl[0] = applied_force

        for _ in range(SUBSTEPS):
            mj_step(self.model, self.data)

        self.step_count += 1
        return force_command

    def calculate_score_of_given_observation(
        self,
        observation: ObservationValue,
        force_command: float,
    ) -> tuple[float, dict[str, float]]:
        # Reward encourages:
        # - pole near upright (cos ~ 1)
        # - staying upright calmly
        # - not running far away
        # - not using huge force
        wrapped_pole_angle = wrap(observation.pole_angle)

        swing_up_score = float(np.cos(wrapped_pole_angle))

        speed_ratio = observation.pole_angular_velocity / SWING_UP_RATE_SCALE
        slow_motion_bonus = float(np.exp(-0.5 * speed_ratio**2))

        if abs(wrapped_pole_angle) < HOLD_BONUS_ANGLE:
            upright_hold_bonus = slow_motion_bonus
        else:
            upright_hold_bonus = 0.0

        cart_position_penalty = 0.05 * observation.cart_position**2
        cart_velocity_penalty = 0.01 * observation.cart_velocity**2
        force_penalty = 0.001 * force_command**2

        reward = (
            swing_up_score
            + HOLD_BONUS_WEIGHT * upright_hold_bonus
            - cart_position_penalty
            - cart_velocity_penalty
            - force_penalty
        )

        if abs(wrapped_pole_angle) < UPRIGHT_CATCH_ANGLE:
            self.caught = True

        info = {
            "upright": float(abs(wrapped_pole_angle) < HOLD_BONUS_ANGLE),
        }
        return float(reward), info

    def is_terminated(self, observation: ObservationValue) -> bool:
        # True failure cases:
        # - cart left the track
        # - after catching upright, the pole fell too far again
        wrapped_pole_angle = wrap(observation.pole_angle)

        if abs(wrapped_pole_angle) < UPRIGHT_CATCH_ANGLE:
            self.caught = True

        cart_out_of_bounds = abs(observation.cart_position) > TERMINATION_POSITION
        fell_after_catch = self.caught and abs(wrapped_pole_angle) > FALL_ANGLE
        return cart_out_of_bounds or fell_after_catch

    def is_truncated(self) -> bool:
        # Time limit reached (not a true failure).
        return self.step_count >= self.max_episode_steps

    def step(
        self, action: np.ndarray
    ) -> tuple[ObservationValue, float, bool, bool, dict[str, float]]:
        # Convenience wrapper used by evaluation / playback.
        force_command = self.apply_action(action)
        observation = self.get_observation()
        reward, info = self.calculate_score_of_given_observation(
            observation, force_command
        )
        terminated = self.is_terminated(observation)
        truncated = self.is_truncated()
        return observation, reward, terminated, truncated, info

    def close(self) -> None:
        # Nothing special to clean up for this environment.
        return None
