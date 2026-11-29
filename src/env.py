"""ဒါက ဂိမ်း။ train.py က ကျောင်းသား။
This file is the game. train.py is the student.

လှည်းက ရထားလမ်းပေါ် လျှောတယ်။ တိုင်က လှည်းပေါ် ပတ္တာတပ်ထားတယ်။
A cart slides on a rail. A pole is hinged to the cart.

ထောင့် ၀ က မတ်တတ်။ အပေါင်းက +x ဘက် ယိမ်းတယ်။ အောက်က π။
Angle 0 is upright. A positive angle leans toward +x. Hanging down is π.

တစ်ဆင့်မှာ လှည်းကို -၁ ကနေ ၁ တွန်းပြီး ဆုပြန်ပေးတယ်။
One step pushes the cart with a number from -1 to 1, then returns a score.

ဆုက တိုင်ဘယ်လောက်မြင့်လဲ ဆိုတာကို ဘယ်လောက်နှေးလဲ နဲ့ မြှောက်ထားတယ်။
The score is how high the pole is, multiplied by how slowly it is moving.
အပေါ်က အမြန်ဖြတ်ရင် ဆု မရသလောက်ဘူး။ အပေါ်ရောက်ပြီး ငြိမ်မှ ဆု ၁ နီးတယ်။
Whipping over the top scores almost nothing. Staying up and settling scores near 1.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from config import (
    ACTION_COMMAND_LIMIT,
    ACTION_SIZE,
    ALREADY_UPRIGHT_ANGLE,
    CART_POSITION_COST,
    CART_POSITION_NOISE,
    COMMAND_COST,
    FALL_ANGLE,
    HANGING_ANGLE_NOISE,
    HELD_ANGLE_DEGREES,
    JOINT_VELOCITY_NOISE,
    MAX_EPISODE_STEPS,
    MODEL_PATH,
    OBSERVATION_SIZE,
    PHYSICS_TIMESTEP,
    RAIL_LIMIT,
    RAIL_PENALTY,
    SLOW_POLE_RATE,
    SUBSTEPS,
    UPRIGHT_ANGLE,
)


def wrap(angle: float) -> float:
    """ထောင့်ကို -π နဲ့ π ကြား ပြန်ခေါက်တယ်။ အပေါ်က ၀၊ အောက်က π သို့မဟုတ် -π။
    Fold an angle into -π to π. Upright is 0, and hanging is π or -π.
    """
    return float((angle + np.pi) % (2 * np.pi) - np.pi)


class CartPoleEnv:
    """လှည်း-တိုင်တစ်စီး။ လုပ်ဆောင်ချက်က -၁ နဲ့ ၁ ကြား အားအမိန့်။
    One cart-pole. Action is a force command in [-1, 1].
    """

    # MuJoCo မော်ဒယ်။ အဆစ်၊ ဒြပ်ထု၊ မော်တာ အကန့်အသတ် ပါတယ်။
    # MuJoCo model. Holds the joints, masses, and motor limit.
    model: mujoco.MjModel
    # အခု စမ်းသပ်အခြေအနေ။ တည်နေရာ၊ အမြန်နှုန်း၊ အားအမိန့် ပါတယ်။
    # Current simulation state. Holds position, velocity, and the force command.
    data: mujoco.MjData
    # မော်တာ အများဆုံးအား၊ နယူတန်။ အမိန့် ၁ က ဒီအား။
    # Maximum motor force in newtons. A command of 1 is this force.
    force: float
    # ပြန်စတဲ့အခါ ကျပန်းယိမ်းမှုအတွက်။
    # Random generator used for the noise on a reset.
    random_generator: np.random.Generator
    # ကွန်ရက်ကို ပေးတဲ့ အခြေအနေအရေအတွက်။
    # Number of values in one observation.
    observation_size: int
    # မူဝါဒ အထွက်အရေအတွက်။
    # Number of policy outputs.
    action_size: int
    # ဒီအပိုင်းမှာ ကုန်သွားတဲ့ ထိန်းချုပ်အဆင့်။
    # Control steps taken in the current episode.
    step_count: int
    # တိုင် အပေါ်နား ရောက်ဖူးပြီးပြီလား။ မှန်ရင် ပြုတ်ကျမှုက အပိုင်းကို ပိတ်တယ်။
    # Whether the pole has already been near upright. A later fall then ends the episode.
    caught: bool

    def __init__(self, xml_path: Path = MODEL_PATH, seed: int = 0) -> None:
        """မော်ဒယ်ကို ဖွင့်ပြီး လှည်းအားအကန့်အသတ်ကို ဖတ်တယ်။
        Load the model and read the cart force limit.
        """
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        if abs(float(self.model.opt.timestep) - PHYSICS_TIMESTEP) > 0.000000001:
            raise RuntimeError(f"model timestep is {self.model.opt.timestep}, expected {PHYSICS_TIMESTEP}")
        if self.model.nu != 1:
            raise RuntimeError(f"expected 1 actuator, model has {self.model.nu}")
        self.force = float(self.model.actuator_ctrlrange[0, 1])
        self.random_generator = np.random.default_rng(seed)
        self.observation_size = OBSERVATION_SIZE
        self.action_size = ACTION_SIZE
        self.step_count = 0
        self.caught = False

    def observation(self) -> np.ndarray:
        """ကွန်ရက်အတွက် အခြေအနေငါးခုကို ပြန်ပေးတယ်။
        Return the five values the network reads.
        """
        pole_angle = float(self.data.qpos[1])
        return np.array(
            [
                self.data.qpos[0],
                self.data.qvel[0],
                np.sin(pole_angle),
                np.cos(pole_angle),
                self.data.qvel[1],
            ],
            dtype=np.float32,
        )

    def reset(
        self,
        pole_angle: float | None = None,
        explore: bool = True,
        cart_position: float | None = None,
        joint_velocity: np.ndarray | None = None,
    ) -> np.ndarray:
        """အပိုင်းသစ်တစ်ခု စတယ်။ ထောင့်မပေးရင် တိုင်က အောက်က စတယ်။
        Start a new episode. With no angle given, the pole starts hanging down.
        """
        mujoco.mj_resetData(self.model, self.data)
        # ပုံမှန်လေ့ကျင့်မှုက အောက်က စတယ်။ ထောင့်၊ လှည်းတည်နေရာ၊ အမြန်နှုန်း ပေးရင် အဲဒါကို သုံးတယ်။
        # The default start hangs down. Passed angle, cart position, and velocity replace that.
        if pole_angle is None:
            pole_angle = np.pi
            if explore:
                pole_angle += float(self.random_generator.uniform(-HANGING_ANGLE_NOISE, HANGING_ANGLE_NOISE))
        if cart_position is None:
            if explore:
                cart_position = float(self.random_generator.uniform(-CART_POSITION_NOISE, CART_POSITION_NOISE))
            else:
                cart_position = 0.0
        if joint_velocity is None:
            if explore:
                joint_velocity = self.random_generator.uniform(-JOINT_VELOCITY_NOISE, JOINT_VELOCITY_NOISE, size=2)
            else:
                joint_velocity = np.zeros(2)
        self.data.qpos[0] = float(cart_position)
        self.data.qvel[:] = np.asarray(joint_velocity, dtype=np.float64)
        self.data.qpos[1] = float(pole_angle)
        self.step_count = 0
        # အပေါ်နားက စရင် ကိုင်ထားရမယ်။ အောက်က စရင် အပေါ်မရောက်မချင်း လွတ်လွတ်လပ်လပ် လွှဲလို့ရတယ်။
        # A start near the top must be held. A hanging start may swing freely until it first reaches the top.
        self.caught = abs(wrap(float(pole_angle))) < ALREADY_UPRIGHT_ANGLE
        mujoco.mj_forward(self.model, self.data)
        return self.observation()

    def step(
        self,
        action: np.ndarray | float,
        perturb: mujoco.MjvPerturb | None = None,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, float]]:
        """အားတစ်ချက် သက်ရောက်၊ ဆုတွက်၊ အပိုင်းပြီးပြီလား ပြန်ပြောတယ်။
        Apply one force command, score it, and report whether the episode ended.

        ပြန်တန်ဖိုးက အခြေအနေ၊ ဆု၊ ပြုတ်ကျလို့ပြီးခြင်း၊ အချိန်ကုန်လို့ပြီးခြင်း၊ အမြင့်နဲ့ ကိုင်ထားမှု။
        Returns observation, reward, ended by a fall, ended by time, and height plus held.
        """
        # အမိန့်ကို -၁ နဲ့ ၁ ကြား ညှပ်ပြီး နယူတန်အဖြစ် ပြောင်းတယ်။
        # Clip the command to -1..1, then convert it to newtons.
        action_as_array: np.ndarray = np.asarray(action, dtype=np.float64).reshape(-1)
        first_number: float = float(action_as_array[0])
        command: float = float(np.clip(first_number, -ACTION_COMMAND_LIMIT, ACTION_COMMAND_LIMIT))
        self.data.ctrl[0] = command * self.force
        for _ in range(SUBSTEPS):
            # ကြည့်ရှုသူက တိုင်ကို ဆွဲနေရင် အဲဒီအားကို ရူပဗေဒအဆင့်တိုင်း ထည့်တယ်။
            # While the viewer is dragging the pole, apply that pull on every physics step.
            if perturb is not None:
                self.data.xfrc_applied[:] = 0.0
                mujoco.mjv_applyPerturbPose(self.model, self.data, perturb, 0)
                mujoco.mjv_applyPerturbForce(self.model, self.data, perturb)
            mujoco.mj_step(self.model, self.data)
        self.step_count += 1

        pole_angle = wrap(float(self.data.qpos[1]))
        cart_position = float(self.data.qpos[0])
        pole_rate = float(self.data.qvel[1])
        # အမြင့်တည်းကို ဆုပေးရင် တိုင်က အပေါ်က ဖြတ်ပစ်တယ်။ နှေးမှုနဲ့ မြှောက်ထားလို့
        # အပေါ်ရောက်ပြီး ငြိမ်မှ ဆု ၁ နီးတယ်။ လှုပ်နေရင် ၀ နီးတယ်။
        # Height alone paid the policy for whipping over the top. Multiplying by
        # how slowly the pole moves keeps the score near 0 until it is up and settling,
        # and near 1 only while it holds.
        height: float = (np.cos(pole_angle) + 1.0) * 0.5
        slow_factor: float = float(np.exp(-0.5 * (pole_rate / SLOW_POLE_RATE) ** 2))
        height_score: float = height * slow_factor
        staying_near_center: float = CART_POSITION_COST * cart_position * cart_position
        using_a_small_force: float = COMMAND_COST * command * command
        reward: float = height_score - staying_near_center - using_a_small_force
        cart_is_near_the_end: bool = abs(cart_position) > RAIL_LIMIT
        if cart_is_near_the_end:
            reward = reward - RAIL_PENALTY

        # အပေါ်နား ရောက်ဖူးပြီးမှ ပြုတ်ရင် အပိုင်းပြီးတယ်။
        # အပေါ်က ဆက်လွှဲနေရင် ဆုရနေမှာမို့ ဒီလိုပိတ်တယ်။
        # Once the pole has been near upright, falling over ends the episode.
        # Continuing to swing through the top would otherwise keep scoring.
        if abs(pole_angle) < UPRIGHT_ANGLE:
            self.caught = True
        fallen = self.caught and abs(pole_angle) > FALL_ANGLE
        timed_out = self.step_count >= MAX_EPISODE_STEPS
        held = abs(pole_angle) < np.deg2rad(HELD_ANGLE_DEGREES)
        return self.observation(), float(reward), bool(fallen), bool(timed_out), {
            "upright": float(height),
            "held": float(held),
        }
