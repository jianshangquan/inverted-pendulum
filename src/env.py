from __future__ import annotations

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
        mujoco.mj_resetData(self.model, self.data)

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
        mujoco.mj_forward(self.model, self.data)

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

    def step(self, action: np.ndarray) -> tuple[ObservationValue, float, bool, bool, dict[str, float]]:
        """Objective: apply one policy action and advance the environment.

        How it works: clip and scale the action into force, step MuJoCo several
        physics substeps, compute observation/reward, and return termination
        flags in Gym style.
        """
        # The policy outputs a normalized action. Convert any array shape into a
        # single scalar, then clip to [-1, 1] so the force command stays valid.
        force_command = float(np.clip(float(np.asarray(action).reshape(-1)[0]), -1.0, 1.0))
        # Scale the normalized command into the real force range from the model.
        applied_force = force_command * self.force_limit
        # data.ctrl[0] is the actuator control input for the cart motor.
        self.data.ctrl[0] = applied_force
        # One control step is larger than one MuJoCo physics timestep, so step
        # the simulator several smaller times while holding the same force.
        for _ in range(SUBSTEPS):
            mujoco.mj_step(self.model, self.data)
        # Count one policy/control step, not one internal MuJoCo substep.
        self.step_count += 1

        # Read the next observation after the physics has advanced.
        observation = self.get_observation()

        # Pull physical values through named helper methods for reward and
        # termination. These helpers hide the MuJoCo qpos/qvel indexes.
        cart_position = self.get_cart_position()
        raw_pole_angle = self.get_raw_pole_angle()
        cart_velocity = self.get_cart_velocity()
        pole_angular_velocity = self.get_pole_angular_velocity()

        # Wrap the pole angle so reward logic treats equivalent rotations the
        # same way. For example, 2*pi is the same physical angle as 0.
        wrapped_pole_angle = wrap(raw_pole_angle)
        # cos(angle) is 1 when upright, 0 sideways, and -1 hanging down.
        # This gives the policy a basic "keep the pole high" reward.
        swing_up_score = float(np.cos(wrapped_pole_angle))
        # Reward slow pole motion near upright. The exponential is near 1 when
        # angular velocity is small and shrinks toward 0 when the pole spins fast.
        slow_motion_bonus = float(
            np.exp(-0.5 * (pole_angular_velocity / SWING_UP_RATE_SCALE) ** 2)
        )
        # Only give the slow-motion bonus when the pole is close enough to
        # upright. Moving slowly while hanging downward should not be rewarded.
        upright_hold_bonus = (
            slow_motion_bonus if abs(wrapped_pole_angle) < HOLD_BONUS_ANGLE else 0.0
        )
        # Total reward:
        # - positive for pole height
        # - extra positive for slow upright holding
        # - small penalties for cart position, cart velocity, and force effort
        reward = (
            swing_up_score
            + HOLD_BONUS_WEIGHT * upright_hold_bonus
            - 0.05 * cart_position**2
            - 0.01 * cart_velocity**2
            - 0.001 * force_command**2
        )

        # Mark the pole as "caught" once it has reached near upright at least
        # once during the episode.
        if abs(wrapped_pole_angle) < UPRIGHT_CATCH_ANGLE:
            self.caught = True

        # Terminate if the cart leaves the allowed rail range. Also terminate if
        # the pole was caught upright and then falls too far away from upright.
        terminated = abs(cart_position) > TERMINATION_POSITION or (
            self.caught and abs(wrapped_pole_angle) > FALL_ANGLE
        )
        # Truncate means "stop because the time limit was reached", not because
        # the task failed.
        truncated = self.step_count >= self.max_episode_steps

        # Return the standard Gym-style step tuple:
        # observation: next neural-network input
        # reward: scalar reward for this step
        # terminated: true failure/success ending
        # truncated: time-limit ending
        # info: extra diagnostics for logging/debugging
        return (
            observation,
            float(reward),
            terminated,
            truncated,
            # Store a simple upright flag in info. Training does not use it, but
            # it is useful for debugging or future logging.
            {"upright": float(abs(wrapped_pole_angle) < HOLD_BONUS_ANGLE)},
        )

    def close(self) -> None:
        """Objective: match the usual environment cleanup API.

        How it works: do nothing because this class does not own a viewer or
        external resource that needs to be closed.
        """
        # This environment does not own an external viewer or file handle, so
        # there is nothing to release. The method exists to match Gym style.
        return None
