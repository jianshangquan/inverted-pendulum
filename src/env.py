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

        မြန်မာ: policy က action တစ်ခုထုတ်ပြီး environment ကို တစ်ဆင့်ရှေ့တိုးစေတယ်။
        action ကို force အဖြစ်ပြောင်း၊ MuJoCo physics ကို substep အများကြီး
        run၊ observation/reward/done flag တွေကို ပြန်ပေးတယ်။
        """
        # The policy outputs a normalized action. Convert any array shape into a
        # single scalar, then clip to [-1, 1] so the force command stays valid.
        # မြန်မာ: policy action က [-1, 1] အတွင်းရှိရမယ်။ အဲဒီ range ထဲမှာပဲ
        # force command ကိုထားဖို့ clip လုပ်တယ်။
        #
        # np.clip(value, -1.0, 1.0) means:
        # - value < -1.0 becomes -1.0
        # - value between -1.0 and 1.0 stays unchanged
        # - value > 1.0 becomes 1.0
        #
        # Example: -2.5 -> -1.0, 0.3 -> 0.3, 3.0 -> 1.0.
        # မြန်မာ: np.clip က တန်ဖိုးကို အနည်းဆုံး -1.0 နဲ့ အများဆုံး 1.0
        # ကြားထဲမှာပဲထားပေးတယ်။
        # np.asarray(action) converts the input into a NumPy array even if the
        # caller passed a list, scalar-like value, or shaped array.
        # မြန်မာ: action ကို NumPy array အဖြစ်ပြောင်းတယ်။
        action_array = np.asarray(action)
        # reshape(-1) flattens any shape into one long list. Example:
        # [[0.25]] becomes [0.25]. Then [0] takes the first action value because
        # this cart-pole has only one actuator.
        # မြန်မာ: reshape(-1) က shape မတူတာတွေကို တစ်ကြောင်းတည်း flatten
        # လုပ်တယ်။ [0] က ပထမ action တန်ဖိုးကိုယူတာ။
        action_scalar = float(action_array.reshape(-1)[0])
        # force_command is the final safe normalized motor command. It is still
        # not measured in newtons yet; it only says "full left" (-1), "no push"
        # (0), or "full right" (1), including values in between.
        # မြန်မာ: force_command က safe ဖြစ်အောင် clip လုပ်ပြီးသား normalized
        # motor command ဖြစ်တယ်။ Newton force မဟုတ်သေးဘူး။
        force_command = float(np.clip(action_scalar, -1.0, 1.0))
        # Scale the normalized command into the real force range from the model.
        # မြန်မာ: normalized action ကို တကယ်သုံးမယ့် motor force အရွယ်အစားအဖြစ်ပြောင်းတယ်။
        applied_force = force_command * self.force_limit
        # data.ctrl[0] is the actuator control input for the cart motor.
        # မြန်မာ: data.ctrl[0] က cart motor ကိုပေးမယ့် force command ဖြစ်တယ်။
        self.data.ctrl[0] = applied_force
        # One policy/control step is 20 ms, but one MuJoCo physics step is only 2 ms. 
        # SUBSTEPS is 10, so this loop does 10 tiny physics steps:
        # 10 * 2 ms = 20 ms. During those 20 ms, the cart keeps using the same
        # force command from self.data.ctrl[0].
        # မြန်မာ: policy က action အသစ်ကို 20 ms တစ်ခါပဲရွေးတယ်။ ဒါပေမယ့်
        # physics က 2 ms တစ်ခါ update ဖြစ်တယ်။ အဲဒါကြောင့် force တူတူနဲ့
        # MuJoCo ကို 10 ကြိမ် step လုပ်ပြီး 20 ms ပြည့်အောင်လုပ်တယ်။
        for _ in range(SUBSTEPS):
            mujoco.mj_step(self.model, self.data)
        # Count one policy/control step, not one internal MuJoCo substep.
        # မြန်မာ: ဒီ counter က policy/control step ကိုရေတွက်တာ၊ MuJoCo substep
        # တစ်ကြိမ်ချင်းကို မရေတွက်ဘူး။
        self.step_count += 1

        # Read the next observation after the physics has advanced.
        # မြန်မာ: physics ရှေ့တိုးပြီးနောက် network အတွက် observation အသစ်ယူတယ်။
        observation: ObservationValue = self.get_observation()

        # Wrap the pole angle so reward logic treats equivalent rotations the
        # same way. MuJoCo's raw angle can keep growing if the pole spins:
        # 0, 2*pi, and 4*pi are different raw numbers but the same physical
        # upright direction. wrap(...) converts them back into [-pi, pi].
        #
        # In this wrapped range:
        # - 0 means the pole is upright.
        # - pi or -pi means the pole is hanging downward.
        # - pi/2 or -pi/2 means the pole is sideways.
        # မြန်မာ: pole လှည့်သွားရင် raw angle က 2*pi, 4*pi စသဖြင့် ကြီးသွားနိုင်တယ်။
        # wrap(...) က အဲဒီ angle ကို [-pi, pi] ထဲပြန်ထည့်တယ်။ 0 က မတ်တတ်၊
        # pi/-pi က အောက်ကိုတွဲကျ၊ pi/2 က ဘေးတိုက်ဖြစ်တယ်။
        wrapped_pole_angle = wrap(observation.pole_angle)
        # cos(angle) turns the pole angle into a height-like score:
        # - cos(0) = 1, so upright gets the best score.
        # - cos(pi/2) = 0, so sideways gets a neutral score.
        # - cos(pi) = -1, so hanging downward gets the worst score.
        # This gives the policy a basic "swing up and keep the pole high"
        # reward before the extra upright-hold bonus is added below.
        # မြန်မာ: cos(angle) ကိုသုံးပြီး pole မြင့်/မမြင့် score ထုတ်တယ်။
        # မတ်တတ်ဆို +1, ဘေးတိုက်ဆို 0, အောက်ကိုတွဲကျဆို -1 ဖြစ်တယ်။
        swing_up_score = float(np.cos(wrapped_pole_angle))
        # Reward slow pole motion near upright.
        #
        # observation.pole_angular_velocity means "how fast the pole angle is
        # changing." A value near 0 means the pole is almost still. A large
        # positive or negative value means the pole is spinning fast.
        #
        # Divide by SWING_UP_RATE_SCALE to measure speed relative to the speed
        # we care about. Then square it so fast clockwise and fast
        # counter-clockwise are both punished the same way.
        #
        # exp(-0.5 * x^2) is close to 1 when x is near 0, and moves toward 0 as
        # x gets larger. Example: x=0 -> 1.0, x=1 -> 0.61, x=2 -> 0.14.
        # မြန်မာ: pole angular velocity က pole ဘယ်လောက်မြန်မြန်လှည့်နေလဲဆိုတာ။
        # 0 နားဆို မလှည့်သလောက်ဖြစ်ပြီး bonus က 1 နားရှိတယ်။ မြန်လာလေလေ
        # exp(...) တန်ဖိုးက 0 ဘက်ကျသွားတယ်။
        slow_motion_bonus = float(
            np.exp(-0.5 * (observation.pole_angular_velocity / SWING_UP_RATE_SCALE) ** 2)
        )
        # Only give the slow-motion bonus when the pole is close enough to
        # upright. This prevents a bad solution where the pole hangs downward
        # and moves slowly, which is easy but not the goal.
        # မြန်မာ: pole က မတ်တတ်နားရောက်မှ ဒီ bonus ကိုပေးတယ်။ အောက်မှာငြိမ်နေတာက
        # လွယ်ပေမယ့် goal မဟုတ်တဲ့အတွက် bonus မပေးဘူး။
        upright_hold_bonus = (
            slow_motion_bonus if abs(wrapped_pole_angle) < HOLD_BONUS_ANGLE else 0.0
        )
        # Total reward combines "what we want" with small penalties:
        #
        # 1. swing_up_score:
        #    Positive when the pole is high/upright, negative when it hangs
        #    downward.
        #
        # 2. HOLD_BONUS_WEIGHT * upright_hold_bonus:
        #    Extra reward for being near upright and moving slowly. The weight
        #    controls how important this holding bonus is.
        #
        # 3. -0.05 * cart_position^2:
        #    Penalize the cart for moving far from the center of the rail.
        #    Squaring means left and right are punished the same way.
        #
        # 4. -0.01 * cart_velocity^2:
        #    Penalize the cart for moving too fast, so it learns smoother motion.
        #
        # 5. -0.001 * force_command^2:
        #    Penalize using large motor force, so the policy does not solve the
        #    task by pushing as hard as possible all the time.
        #
        # မြန်မာ: reward စုစုပေါင်းမှာ pole ကိုမြင့်အောင်ထားတာနဲ့ မတ်တတ်နားမှာ
        # နှေးနှေးထိန်းတာကို ဆုပေးတယ်။ cart အလယ်ကနေ ဝေးတာ၊ cart မြန်တာ၊ force
        # အရမ်းကြီးသုံးတာတွေကို penalty နုတ်တယ်။
        reward = (
            swing_up_score
            + HOLD_BONUS_WEIGHT * upright_hold_bonus
            - 0.05 * observation.cart_position**2
            - 0.01 * observation.cart_velocity**2
            - 0.001 * force_command**2
        )

        # Mark the pole as "caught" once it has reached near upright at least
        # once during the episode.
        #
        # Why keep this flag? Before the pole is caught, it is allowed to be far
        # away because the task starts from difficult angles, sometimes hanging
        # downward. After the pole has reached upright once, falling far away
        # again should end the episode because the policy failed to hold it.
        # မြန်မာ: pole က မတ်တတ်နားတစ်ခါရောက်ဖူးရင် caught=True ဖြစ်တယ်။
        # အဲဒီနောက် ပြန်ဝေးသွားရင် balance မထိန်းနိုင်တာလို့ယူပြီး episode ကို
        # အဆုံးသတ်နိုင်ဖို့ ဒီ flag ကိုသိမ်းထားတာ။
        if abs(wrapped_pole_angle) < UPRIGHT_CATCH_ANGLE:
            self.caught = True

        # terminated means the episode ended because the physical task failed.
        #
        # Failure case 1: the cart moved too far left or right on the rail.
        # abs(...) is used because both directions are bad.
        #
        # Failure case 2: the pole was already caught near upright, but later
        # moved farther than FALL_ANGLE away from upright. This teaches the
        # policy that swing-up is not enough; it must keep balancing afterward.
        # မြန်မာ: terminated=True ဆိုတာ task ပျက်လို့ episode ပြီးတာ။ cart က rail
        # အပြင်ထွက်သွားရင်ဖြစ်နိုင်တယ်၊ ဒါမှမဟုတ် pole ကိုမတ်တတ်နားရောက်ပြီးမှ
        # ပြန်ပြုတ်သွားရင်လည်း ဖြစ်နိုင်တယ်။
        terminated = abs(observation.cart_position) > TERMINATION_POSITION or (
            self.caught and abs(wrapped_pole_angle) > FALL_ANGLE
        )
        # truncated means "stop because the time limit was reached", not because
        # the task failed. This is like saying: the episode ran long enough, so
        # start a new one even if the cart and pole are still valid.
        # မြန်မာ: truncated=True ဆိုတာ task မပျက်ဘဲ time limit ပြည့်လို့ episode
        # ကိုရပ်တာ။
        truncated = self.step_count >= self.max_episode_steps

        # Return the standard Gym-style step tuple:
        #
        # observation:
        #   The next ObservationValue after applying the action. The training
        #   loop feeds this into the network on the next step.
        #
        # reward:
        #   One float score for the action that just happened. PPO later uses
        #   many rewards to decide which actions were good or bad.
        #
        # terminated:
        #   True when the environment ended because of task failure, such as the
        #   cart leaving the rail or the caught pole falling.
        #
        # truncated:
        #   True when the episode ended only because the time limit was reached.
        #
        # info:
        #   Extra diagnostics. Training does not need this for PPO math, but it
        #   is useful for logging/debugging.
        #
        # မြန်မာ: return tuple က Gym style ဖြစ်တယ်။ observation က နောက် input၊
        # reward က ဒီ action ရဲ့ score၊ terminated က task ပျက်လို့ပြီးတာ၊
        # truncated က time limit ကြောင့်ပြီးတာ၊ info က debug/logging အတွက်ပါ။
        return (
            observation,
            float(reward),
            terminated,
            truncated,
            # Store a simple upright flag in info:
            # 1.0 means the pole is inside the upright bonus angle on this step.
            # 0.0 means it is outside that angle.
            # မြန်မာ: upright=1.0 ဆိုရင် ဒီ step မှာ pole က မတ်တတ် bonus angle
            # အတွင်းမှာရှိတယ်။ 0.0 ဆိုရင် အပြင်မှာရှိတယ်။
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
