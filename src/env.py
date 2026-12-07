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

# MuJoCo re-exports these from a pybind11 extension (`mujoco._functions`).
# They exist at runtime, but type checkers often cannot see them on `mujoco`.
_MjStepFn = Callable[[Any, Any], None]
mj_step = cast(_MjStepFn, getattr(mujoco, "mj_step"))
mj_forward = cast(_MjStepFn, getattr(mujoco, "mj_forward"))
mj_resetData = cast(_MjStepFn, getattr(mujoco, "mj_resetData"))


def wrap(angle: float) -> float:
    """Objective: express any pole angle as an equivalent angle in [-pi, pi].

    How it works: shift by pi, take modulo 2*pi, then shift back by pi.
    """
    # MuJoCo lets the pole angle keep increasing forever as it spins.
    # For reward and termination checks, it is easier to work with the same
    # physical angle wrapped into [-pi, pi]. In that range:
    # - 0 means upright.
    # - pi or -pi means hanging downward.
    return float((angle + np.pi) % (2 * np.pi) - np.pi)


class CartPoleEnv:
    def __init__(self) -> None:
        """Objective: create one MuJoCo cart-pole environment.

        How it works: load the XML model, create live simulation data, check
        physics timing, read the force limit, and initialize episode counters.
        """
        # Load the cart-pole XML model. The XML describes the bodies, joints,
        # actuator, geometry, and physics options used by MuJoCo.
        self.model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
        # MjData stores the live simulation state: positions, velocities,
        # controls, contacts, and other values that change as the world steps.
        self.data = mujoco.MjData(self.model)
        # Keep the Python config and the XML physics timestep in sync. If they
        # disagree, CONTROL_TIMESTEP / SUBSTEPS would no longer mean what the
        # training code expects.
        if abs(float(self.model.opt.timestep) - PHYSICS_TIMESTEP) > 1e-9:
            raise RuntimeError(
                f"model timestep is {self.model.opt.timestep}, expected {PHYSICS_TIMESTEP}"
            )
        # Read the actuator limit from the MuJoCo model. This converts the
        # policy's normalized action in [-1, 1] into a real force in newtons.
        self.force_limit = float(self.model.actuator_ctrlrange[0, 1])
        # If the XML does not provide a useful positive limit, fall back to the
        # force limit from config.py.
        if self.force_limit <= 0:
            self.force_limit = FORCE_LIMIT
        # Count how many control steps have happened in this episode.
        self.step_count = 0
        # Maximum control steps before the episode is truncated by time limit.
        self.max_episode_steps = MAX_EPISODE_STEPS
        # Once the pole has been near upright, this becomes True. After that,
        # falling far away from upright ends the episode.
        self.caught = False

    def reset(self, pole_angle: float | None = None) -> None:
        """Objective: start a new episode.

        How it works: reset MuJoCo, choose a start angle, place the cart and
        pole, refresh physics state, and reset episode bookkeeping. Call
        get_observation() afterward to read the starting observation.
        """
        # Start from MuJoCo's default state, then apply our custom start pose.
        self._clear_simulation()
        # Choose either the requested pole angle or the default hanging-down
        # angle with a little noise.
        starting_pole_angle = self._resolve_starting_pole_angle(pole_angle)
        # Put the cart and pole at the chosen starting pose.
        self._set_starting_pose(starting_pole_angle)
        # Tell MuJoCo to recompute derived values after manually changing qpos.
        self._refresh_derived_state()
        # Reset episode counters and caught/upright state.
        self._begin_episode(starting_pole_angle)

    def _clear_simulation(self) -> None:
        """Objective: wipe the MuJoCo state back to the model defaults.

        How it works: call MuJoCo's reset helper on this model/data pair.
        """
        # This resets qpos, qvel, controls, timers, and other simulation data.
        mj_resetData(self.model, self.data)

    def _resolve_starting_pole_angle(self, pole_angle: float | None) -> float:
        """Objective: choose the pole angle for the next reset.

        How it works: use the caller's angle when provided; otherwise sample a
        small random offset around the downward angle.
        """
        # If the caller gives an explicit angle, use it. Training uses this for
        # curriculum starts; playback uses it to force the pole downward.
        if pole_angle is not None:
            return float(pole_angle)
        # No explicit angle means start near downward. Downward is pi radians
        # because upright is 0 in this model.
        return float(np.pi + np.random.uniform(-DOWNWARD_ANGLE_NOISE, DOWNWARD_ANGLE_NOISE))

    def _set_starting_pose(self, pole_angle: float) -> None:
        """Objective: place the cart and pole at the episode start.

        How it works: write directly into MuJoCo qpos for positions/angle and
        qvel for velocities.
        """
        # qpos[0] is the cart position along the rail. Add a tiny random offset
        # so the policy does not only learn from exactly x = 0.
        self.data.qpos[0] = np.random.uniform(-0.05, 0.05)
        # qpos[1] is the pole angle in radians.
        self.data.qpos[1] = pole_angle
        # qvel holds joint velocities: cart velocity and pole angular velocity.
        # Starting them at zero makes each episode begin from rest.
        self.data.qvel[:] = 0.0

    def _refresh_derived_state(self) -> None:
        """Objective: make MuJoCo consistent after manual state edits.

        How it works: run mj_forward so derived positions, velocities, and
        kinematics match the new qpos/qvel values.
        """
        # After editing qpos/qvel directly, mj_forward updates MuJoCo's derived
        # quantities so sensors, positions, and later stepping are consistent.
        mj_forward(self.model, self.data)

    def _begin_episode(self, pole_angle: float) -> None:
        """Objective: reset episode bookkeeping.

        How it works: set the step count to zero and decide whether the pole is
        already close enough to upright to count as caught.
        """
        # This is the first control step of the new episode.
        self.step_count = 0
        # If the episode starts already near upright, mark it as caught so a
        # later fall can terminate the episode.
        self.caught = abs(wrap(float(pole_angle))) < UPRIGHT_CATCH_ANGLE

    def get_cart_position(self) -> float:
        """Objective: read the cart position from MuJoCo.

        How it works: MuJoCo stores joint positions in data.qpos. In this model,
        qpos[0] is the cart's horizontal position on the rail.
        """
        # qpos[0] means cart position. Wrapping it in a method keeps that array
        # index knowledge inside the environment class.
        return float(self.data.qpos[0])

    def get_raw_pole_angle(self) -> float:
        """Objective: read the raw pole angle from MuJoCo.

        How it works: MuJoCo stores joint positions in data.qpos. In this model,
        qpos[1] is the pole angle in radians, and it can keep increasing or
        decreasing past pi when the pole spins around.
        """
        # qpos[1] means raw pole angle in radians.
        return float(self.data.qpos[1])

    def get_cart_velocity(self) -> float:
        """Objective: read the cart velocity from MuJoCo.

        How it works: MuJoCo stores joint velocities in data.qvel. In this
        model, qvel[0] is the cart's horizontal velocity.
        """
        # qvel[0] means cart velocity.
        return float(self.data.qvel[0])

    def get_pole_angular_velocity(self) -> float:
        """Objective: read how fast the pole angle is changing.

        How it works: MuJoCo stores joint velocities in data.qvel. In this
        model, qvel[1] is the pole's angular velocity in radians per second.
        """
        # qvel[1] means pole angular velocity.
        return float(self.data.qvel[1])

    def get_observation(self) -> ObservationValue:
        """Objective: build the neural-network observation vector.

        How it works: read MuJoCo position/velocity state, scale large values,
        and represent pole angle with sin/cos for smooth learning.
        """
        # Read named values through helper methods instead of using qpos/qvel
        # indexes here.
        cart_position = self.get_cart_position()
        pole_angle = self.get_raw_pole_angle()
        cart_velocity = self.get_cart_velocity()
        pole_angular_velocity = self.get_pole_angular_velocity()
        # ObservationValue builds and holds the exact five-value NumPy array the
        # network expects. Call get_value() when raw NumPy data is needed.
        return ObservationValue(
            cart_position=cart_position,
            pole_angle=pole_angle,
            cart_velocity=cart_velocity,
            pole_angular_velocity=pole_angular_velocity,
        )

    def apply_action(self, action: np.ndarray) -> float:
        """Apply one control action: set force and run MuJoCo physics only.

        Returns:
            force_command: clipped normalized action in [-1, 1]. Needed later
            by score_transition() for the small force penalty.

        မြန်မာ: action ကို force အဖြစ်တင်ပြီး MuJoCo substep တွေပဲ run တယ်။
        observation/reward မတွက်သေးဘူး။
        """
        # The policy outputs a normalized action. Convert any array shape into a
        # single scalar, then clip to [-1, 1] so the force command stays valid.
        #
        # np.clip(value, -1.0, 1.0) means:
        # - value < -1.0 becomes -1.0
        # - value between -1.0 and 1.0 stays unchanged
        # - value > 1.0 becomes 1.0
        #
        # Example: -2.5 -> -1.0, 0.3 -> 0.3, 3.0 -> 1.0.
        # np.asarray(action) converts list/scalar-like input into a NumPy array.
        action_array = np.asarray(action)
        # reshape(-1) flattens any shape into one long list. Example:
        # [[0.25]] becomes [0.25]. Then [0] takes the first action value because
        # this cart-pole has only one actuator.
        action_scalar = float(action_array.reshape(-1)[0])
        # force_command is the safe normalized motor command in [-1, 1].
        # It is not newtons yet: -1 = full left, 0 = no push, 1 = full right.
        force_command = float(np.clip(action_scalar, -1.0, 1.0))
        # Scale the normalized command into the real force range from the model.
        applied_force = force_command * self.force_limit
        # data.ctrl[0] is the actuator control input for the cart motor.
        self.data.ctrl[0] = applied_force
        # One policy/control step is 20 ms; one MuJoCo physics step is 2 ms.
        # SUBSTEPS=10 -> 10 * 2 ms = 20 ms with the same force command.
        for _ in range(SUBSTEPS):
            mj_step(self.model, self.data)
        # Count one policy/control step, not one internal MuJoCo substep.
        self.step_count += 1
        return force_command

    def calculate_score_of_given_observation(
        self,
        observation: ObservationValue,
        force_command: float,
    ) -> tuple[float, dict[str, float]]:
        """Compute reward (and info) after physics. Does not check done flags.

        Call is_terminated(observation) and is_truncated() separately.

        မြန်မာ: reward ပဲတွက်တယ်။ terminated/truncated ကို သီးခြား function နဲ့စစ်။
        """
        # Wrap the pole angle so reward logic treats equivalent rotations the
        # same way. MuJoCo's raw angle can keep growing if the pole spins:
        # 0, 2*pi, and 4*pi are different raw numbers but the same physical
        # upright direction. wrap(...) converts them back into [-pi, pi].
        #
        # In this wrapped range:
        # - 0 means the pole is upright.
        # - pi or -pi means the pole is hanging downward.
        # - pi/2 or -pi/2 means the pole is sideways.
        wrapped_pole_angle = wrap(observation.pole_angle)
        # cos(angle) turns the pole angle into a height-like score:
        # - cos(0) = 1, so upright gets the best score.
        # - cos(pi/2) = 0, so sideways gets a neutral score.
        # - cos(pi) = -1, so hanging downward gets the worst score.
        swing_up_score = float(np.cos(wrapped_pole_angle))
        # Reward slow pole motion near upright.
        # pole_angular_velocity near 0 -> almost still; large -> spinning fast.
        # exp(-0.5 * x^2): x=0 -> 1.0, x=1 -> 0.61, x=2 -> 0.14.
        slow_motion_bonus = float(
            np.exp(-0.5 * (observation.pole_angular_velocity / SWING_UP_RATE_SCALE) ** 2)
        )
        # Only give the slow-motion bonus when the pole is close enough to
        # upright. Prevents rewarding a pole that hangs still downward.
        upright_hold_bonus = (
            slow_motion_bonus if abs(wrapped_pole_angle) < HOLD_BONUS_ANGLE else 0.0
        )
        # Total reward:
        # 1. swing_up_score: high/upright good, hanging bad
        # 2. HOLD_BONUS_WEIGHT * upright_hold_bonus: hold near upright slowly
        # 3. -0.05 * cart_position^2: stay near rail center
        # 4. -0.01 * cart_velocity^2: smoother cart motion
        # 5. -0.001 * force_command^2: avoid always pushing hard
        reward = (
            swing_up_score
            + HOLD_BONUS_WEIGHT * upright_hold_bonus
            - 0.05 * observation.cart_position**2
            - 0.01 * observation.cart_velocity**2
            - 0.001 * force_command**2
        )

        # Mark the pole as "caught" once it has reached near upright at least
        # once. After caught, falling far away ends the episode via is_terminated.
        if abs(wrapped_pole_angle) < UPRIGHT_CATCH_ANGLE:
            self.caught = True

        info = {"upright": float(abs(wrapped_pole_angle) < HOLD_BONUS_ANGLE)}
        return float(reward), info

    def is_terminated(self, observation: ObservationValue) -> bool:
        """True when the task failed: cart off rail, or caught pole fell.

        Also updates self.caught if the pole is near upright on this observation,
        so fall-after-catch detection stays correct even if called alone.

        မြန်မာ: task ပျက်လား စစ်တယ် (cart အပြင်ထွက် / caught pole ပြုတ်)။
        """
        wrapped_pole_angle = wrap(observation.pole_angle)
        if abs(wrapped_pole_angle) < UPRIGHT_CATCH_ANGLE:
            self.caught = True
        return abs(observation.cart_position) > TERMINATION_POSITION or (
            self.caught and abs(wrapped_pole_angle) > FALL_ANGLE
        )

    def is_truncated(self) -> bool:
        """True when the episode hit the time limit (not a physical failure).

        မြန်မာ: time limit ပြည့်လို့ episode ရပ်ရလား စစ်တယ်။
        """
        return self.step_count >= self.max_episode_steps

    def step(self, action: np.ndarray) -> tuple[ObservationValue, float, bool, bool, dict[str, float]]:
        """Gym-style wrapper: apply action, read obs, score, then check done.

        Split under the hood as:
          force_command = apply_action(action)
          observation = get_observation()
          reward, info = score_transition(...)
          terminated = is_terminated(observation)
          truncated = is_truncated()

        မြန်မာ: step() က အောက်က အပိုင်းတွေကို ဆက်ခေါ်ပေးတဲ့ Gym wrapper။
        """
        force_command = self.apply_action(action)
        observation = self.get_observation()
        reward, info = self.calculate_score_of_given_observation(observation, force_command)
        terminated = self.is_terminated(observation)
        truncated = self.is_truncated()
        return observation, reward, terminated, truncated, info

    def close(self) -> None:
        """Objective: match the usual environment cleanup API.

        How it works: do nothing because this class does not own a viewer or
        external resource that needs to be closed.
        """
        # This environment does not own an external viewer or file handle, so
        # there is nothing to release. The method exists to match Gym style.
        return None
