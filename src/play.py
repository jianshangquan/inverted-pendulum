"""သင်ပြီးသား ကွန်ရက်ကို ကြည့်တဲ့ ဖိုင်။ ဒီဖိုင်က မသင်တော့ဘူး။
This file only watches a network that is already trained. It does not learn.

make watch က ပြတင်းဖွင့်တယ်။ တိုင်က အောက်က စတယ်။
make watch opens the window. The pole starts hanging down.

တိုင်ကို နှစ်ခါနှိပ်၊ ပြီးရင် Ctrl ဖိပြီး ညာဘက်မောက်စ် ဆွဲရင် ဆွဲလို့ရတယ်။
Double-click the pole, then hold Ctrl and right-drag to pull it.

အပေါ်မှာ ၁၀ စက္ကန့် ငြိမ်နေရင် အောက်ကို ပြန်ချတယ်။
After it has stayed upright for 10 seconds, it is hung down again.

make check က ပြတင်းမဖွင့်ဘဲ အောင်မြင်သလား စစ်တယ်။
make check asks whether it succeeds, without opening a window.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import mujoco.viewer

from config import (
    CAMERA_AZIMUTH,
    CAMERA_DISTANCE,
    CAMERA_ELEVATION,
    CAMERA_LOOKAT,
    CHECK_CART_LIMIT,
    CHECK_FINAL_ANGLE_DEGREES,
    CHECK_HOLD_FRACTION,
    CHECK_SEED,
    CONTROL_TIMESTEP,
    EVALUATION_HANG_SECONDS,
    EVALUATION_TAIL_SECONDS,
    LOG_INTERVAL,
    PLAY_SEED,
    PREVIEW_SEED_OFFSET,
    UPRIGHT_HOLD_DEGREES,
    UPRIGHT_HOLD_SECONDS,
)
from env import CartPoleEnv, wrap
from action import deterministic_action
from checkpoint import load_policy
from network import ActorCritic


def _viewer_available() -> bool:
    """macOS မှာ ပြတင်းကို mjpython နဲ့သာ ဖွင့်လို့ရတယ်။
    On macOS the viewer window only opens under mjpython.
    """
    return Path(sys.executable).name.startswith("mjpython")


def _frame_camera(viewer: mujoco.viewer.Handle) -> None:
    """ကင်မရာကို လှည်း-တိုင်တစ်ခုလုံး မြင်အောင် ထားတယ်။
    Aim the camera so the whole cart-pole is in frame.
    """
    viewer.cam.azimuth = CAMERA_AZIMUTH
    viewer.cam.elevation = CAMERA_ELEVATION
    viewer.cam.distance = CAMERA_DISTANCE
    viewer.cam.lookat[:] = CAMERA_LOOKAT


def rollout_policy(
    environment: CartPoleEnv,
    network: ActorCritic,
    observation_mean: np.ndarray,
    observation_variance: np.ndarray,
    pole_angle: float,
    seconds: float,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """ပေးထားတဲ့ ထောင့်က စပြီး ပျမ်းမျှအားနဲ့ ကစားတယ်။ ခေါက်ထားတဲ့ ထောင့်တွေ ပြန်ပေးတယ်။
    Play the mean action from a fixed pole angle. Returns the wrapped angles.

    ကျပန်းအား မသုံးဘူး။ အကဲဖြတ်နဲ့ စစ်ဆေးမှုက ဒီလမ်းကြောင်းကို သုံးတယ်။
    No random force is added. Evaluation and the headless check use this path.
    """
    observation = environment.reset(pole_angle=pole_angle, explore=False)
    steps = int(round(seconds / CONTROL_TIMESTEP))
    angles: list[float] = []
    cart_positions: list[float] = []
    ended = False
    was_training = network.training
    network.eval()
    try:
        for _ in range(steps):
            action = deterministic_action(network, observation, observation_mean, observation_variance)
            observation, _, terminated, truncated, _ = environment.step(action)
            angles.append(wrap(float(environment.data.qpos[1])))
            cart_positions.append(float(environment.data.qpos[0]))
            if terminated or truncated:
                # ပြုတ်ကျလို့ ပြီးတာကိုပဲ ended လို့ မှတ်တယ်။ အချိန်ကုန်တာ မဟုတ်ဘူး။
                # ended is a fall. Running out of time is not.
                ended = bool(terminated)
                break
    finally:
        network.train(was_training)
    return (
        np.asarray(angles, dtype=np.float64),
        np.asarray(cart_positions, dtype=np.float64),
        ended,
    )


def upright_fraction(angles: np.ndarray, last_seconds: float | None = None) -> float:
    """ထောင့် ၁၅ ဒီဂရီထက် နည်းတဲ့ အချိန်အပိုင်း။ နောက်ဆုံးစက္ကန့်တွေပဲ ကြည့်လို့ရတယ်။
    Fraction of time the pole stays inside 15 degrees. Can look at only the last seconds.
    """
    if angles.size == 0:
        return 0.0
    if last_seconds is not None:
        count = int(round(last_seconds / CONTROL_TIMESTEP))
        angles = angles[-count:]
    return float(np.mean(np.abs(angles) < np.deg2rad(15.0)))


def describe_rollout(
    name: str,
    angles: np.ndarray,
    cart_positions: np.ndarray,
    ended: bool,
    tail: float | None,
) -> tuple[float, float, float, bool]:
    """ကိုင်ထားမှု၊ နောက်ဆုံးထောင့်၊ လှည်းတည်နေရာ၊ ပြီးပြီလား ကို ပုံနှိပ်ပြီး ပြန်ပေးတယ်။
    Print and return the hold fraction, final angle, cart position, and whether it ended.
    """
    final_angle = np.rad2deg(angles[-1]) if angles.size else float("nan")
    final_cart_position = cart_positions[-1] if cart_positions.size else float("nan")
    held = upright_fraction(angles, tail)
    span = "tail" if tail is not None else "full"
    print(
        f"{name}: {span} upright {held:.2f}  "
        f"final {final_angle:+.1f} deg  cart {final_cart_position:+.3f} m  "
        f"ended {ended}"
    )
    return held, float(final_angle), float(final_cart_position), ended


def check_policy(
    network: ActorCritic,
    observation_mean: np.ndarray,
    observation_variance: np.ndarray,
) -> bool:
    """အောက်က စပြီး အပေါ်တင်၊ ကိုင်ထားနိုင်ရင် အောင်တယ်။
    Start hanging down, swing up, and pass only if it finishes holding upright.

    ပြုတ်မကျရ၊ နောက်ဆုံး ၄ စက္ကန့် ကိုင်ထားရ၊ နောက်ဆုံးထောင့် သေးရ၊ လှည်းက ရထားလမ်းအလယ်နား ရှိရမယ်။
    It must not fall, must hold the last 4 seconds, finish near upright, and keep the cart near the rail center.
    """
    environment = CartPoleEnv(seed=CHECK_SEED)
    angles, cart_positions, ended = rollout_policy(
        environment, network, observation_mean, observation_variance, np.pi, EVALUATION_HANG_SECONDS
    )
    held, final_angle, final_cart_position, ended = describe_rollout(
        "from down", angles, cart_positions, ended, EVALUATION_TAIL_SECONDS
    )
    did_not_fall: bool = not ended
    held_long_enough: bool = held >= CHECK_HOLD_FRACTION
    finished_upright: bool = abs(final_angle) < CHECK_FINAL_ANGLE_DEGREES
    cart_near_the_center: bool = abs(final_cart_position) < CHECK_CART_LIMIT
    passed: bool = did_not_fall and held_long_enough and finished_upright and cart_near_the_center
    print(f"check: {'ok' if passed else 'failed'}")
    return passed


def preview_policy(
    network: ActorCritic,
    observation_mean: np.ndarray,
    observation_variance: np.ndarray,
    update: int,
) -> None:
    """လေ့ကျင့်နေစဉ် အောက်က တစ်ခါ လွှဲပြပြီး လေ့ကျင့်မှုကို ပြန်ဆက်တယ်။
    During training, show one swing-up from hanging, then return to training.

    mjpython မဟုတ်ရင် ဒီအကြိုကြည့်ကို ကျော်တယ်။
    This preview is skipped unless the program was started with mjpython.
    """
    if not _viewer_available():
        return
    import mujoco.viewer

    environment = CartPoleEnv(seed=PREVIEW_SEED_OFFSET + update)
    observation = environment.reset(pole_angle=np.pi, explore=False)
    network.eval()
    print(f"viewer  update {update}  (one episode, then training resumes)")
    try:
        with mujoco.viewer.launch_passive(environment.model, environment.data) as viewer:
            _frame_camera(viewer)
            while viewer.is_running():
                started = time.time()
                action = deterministic_action(network, observation, observation_mean, observation_variance)
                observation, _, terminated, truncated, _ = environment.step(action)
                viewer.sync()
                if terminated or truncated:
                    break
                remaining = CONTROL_TIMESTEP - (time.time() - started)
                if remaining > 0:
                    time.sleep(remaining)
    except Exception as error:
        print(error)
        print("Start training with: mjpython src/main.py")
    finally:
        network.train()


def play(checkpoint: Path) -> None:
    """MuJoCo ပြတင်းဖွင့်ပြီး သိမ်းထားတဲ့ မူဝါဒကို ပြေးတယ်။
    Open the MuJoCo window and run the policy stored in checkpoint.

    တိုင်က အောက်က စတယ်။ တိုင်ကို နှစ်ခါနှိပ်၊ ပြီးရင် Ctrl ဖိပြီး ညာဘက်မောက်စ် ဆွဲပါ။
    The pole starts hanging down. Double-click it, then Ctrl-right-drag to pull it.
    """
    import mujoco.viewer

    network, observation_mean, observation_variance = load_policy(checkpoint)
    environment = CartPoleEnv(seed=PLAY_SEED)
    observation = environment.reset(pole_angle=np.pi, explore=False)
    upright_time = 0.0
    print("Drag the pole: double-click it, then Ctrl-right-drag.")
    with mujoco.viewer.launch_passive(environment.model, environment.data) as viewer:
        _frame_camera(viewer)
        next_log = 0.0
        while viewer.is_running():
            started = time.time()
            with viewer.lock():
                dragging = int(viewer.perturb.active) != 0
                action = deterministic_action(network, observation, observation_mean, observation_variance)
                # ဆွဲနေတဲ့အားကို ရူပဗေဒအဆင့်တိုင်း ထည့်တယ်။
                # The drag force is applied on every physics step.
                observation, _, _, _, _ = environment.step(action, perturb=viewer.perturb)
            viewer.sync()
            pole_angle = wrap(float(environment.data.qpos[1]))
            # ဆွဲနေချိန် ကိုင်ထားချိန်ကို မရေတွက်ဘူး။
            # Time spent being dragged does not count as holding upright.
            if abs(pole_angle) < np.deg2rad(UPRIGHT_HOLD_DEGREES) and not dragging:
                upright_time += CONTROL_TIMESTEP
            else:
                upright_time = 0.0
            if environment.data.time >= next_log:
                print(
                    f"t={environment.data.time:5.2f}s  theta={np.rad2deg(pole_angle):+7.2f} deg  "
                    f"cart={environment.data.qpos[0]:+6.3f} m  force={environment.data.ctrl[0]:+6.2f} N"
                )
                next_log += LOG_INTERVAL
            # အပေါ်မှာ ၁၀ စက္ကန့် ကိုင်ထားပြီးရင် အောက်ကို ပြန်ချတယ်။
            # After it has held upright for 10 seconds, hang it again.
            if upright_time >= UPRIGHT_HOLD_SECONDS:
                with viewer.lock():
                    observation = environment.reset(pole_angle=np.pi, explore=False)
                upright_time = 0.0
                next_log = 0.0
                viewer.sync()
            remaining = CONTROL_TIMESTEP - (time.time() - started)
            if remaining > 0:
                time.sleep(remaining)
