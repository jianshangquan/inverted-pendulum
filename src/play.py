"""Run a saved policy in the viewer, or check it without one."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

from env import CONTROL_DT, CartPoleEnv, wrap
from policy import deterministic_action, load_policy


def _viewer_available():
    return Path(sys.executable).name.startswith("mjpython")


def _frame_camera(viewer):
    viewer.cam.azimuth = 90
    viewer.cam.elevation = -8
    viewer.cam.distance = 3.6
    viewer.cam.lookat[:] = [0.0, 0.0, 0.7]


def rollout_policy(env, net, mean, var, theta: float, seconds: float):
    """Mean-action episode from a fixed pole angle. Returns wrapped angles."""
    obs = env.reset(theta=theta, explore=False)
    steps = int(round(seconds / CONTROL_DT))
    angles = []
    carts = []
    ended = False
    was_training = net.training
    net.eval()
    try:
        for _ in range(steps):
            obs, _, terminated, truncated, _ = env.step(deterministic_action(net, obs, mean, var))
            angles.append(wrap(float(env.d.qpos[1])))
            carts.append(float(env.d.qpos[0]))
            if terminated or truncated:
                ended = bool(terminated)
                break
    finally:
        net.train(was_training)
    return np.asarray(angles), np.asarray(carts), ended


def upright_fraction(angles: np.ndarray, last_seconds: float | None = None) -> float:
    if angles.size == 0:
        return 0.0
    if last_seconds is not None:
        count = int(round(last_seconds / CONTROL_DT))
        angles = angles[-count:]
    return float(np.mean(np.abs(angles) < np.deg2rad(15.0)))


def describe_rollout(name: str, angles: np.ndarray, carts: np.ndarray, ended: bool, tail: float | None):
    final_angle = np.rad2deg(angles[-1]) if angles.size else float("nan")
    final_cart = carts[-1] if carts.size else float("nan")
    held = upright_fraction(angles, tail)
    span = "tail" if tail is not None else "full"
    print(
        f"{name}: {span} upright {held:.2f}  "
        f"final {final_angle:+.1f} deg  cart {final_cart:+.3f} m  "
        f"ended {ended}"
    )
    return held, final_angle, final_cart, ended


def check_policy(net, mean, var) -> bool:
    """Start hanging down, swing up, and finish holding upright."""
    env = CartPoleEnv(seed=1)
    angles, carts, ended = rollout_policy(env, net, mean, var, np.pi, 12.0)
    held, final_angle, final_cart, ended = describe_rollout(
        "from down", angles, carts, ended, 4.0
    )
    ok = (not ended) and held >= 0.75 and abs(final_angle) < 15.0 and abs(final_cart) < 0.5
    print(f"check: {'ok' if ok else 'failed'}")
    return ok


def preview_policy(net, obs_mean, obs_var, update: int):
    """Show one swing-up from hanging, then return to training."""
    if not _viewer_available():
        return
    import mujoco.viewer

    env = CartPoleEnv(seed=10_000 + update)
    obs = env.reset(theta=np.pi, explore=False)
    net.eval()
    print(f"viewer  update {update}  (one episode, then training resumes)")
    try:
        with mujoco.viewer.launch_passive(env.m, env.d) as viewer:
            _frame_camera(viewer)
            while viewer.is_running():
                started = time.time()
                obs, _, terminated, truncated, _ = env.step(
                    deterministic_action(net, obs, obs_mean, obs_var)
                )
                viewer.sync()
                if terminated or truncated:
                    break
                remaining = CONTROL_DT - (time.time() - started)
                if remaining > 0:
                    time.sleep(remaining)
    except Exception as exc:
        print(exc)
        print("Start training with: mjpython src/train.py")
    finally:
        net.train()


def play(checkpoint: Path):
    """Open the MuJoCo window and run the policy stored in checkpoint.

    The pole starts hanging down. Double-click it, then Ctrl-right-drag to pull it.
    """
    import mujoco.viewer

    net, mean, var = load_policy(checkpoint)
    env = CartPoleEnv(seed=0)
    obs = env.reset(theta=np.pi, explore=False)
    upright_time = 0.0
    print("Drag the pole: double-click it, then Ctrl-right-drag.")
    with mujoco.viewer.launch_passive(env.m, env.d) as viewer:
        _frame_camera(viewer)
        next_log = 0.0
        while viewer.is_running():
            started = time.time()
            with viewer.lock():
                dragging = int(viewer.perturb.active) != 0
                obs, _, _, _, _ = env.step(
                    deterministic_action(net, obs, mean, var),
                    perturb=viewer.perturb,
                )
            viewer.sync()
            angle = wrap(float(env.d.qpos[1]))
            if abs(angle) < np.deg2rad(25.0) and not dragging:
                upright_time += CONTROL_DT
            else:
                upright_time = 0.0
            if env.d.time >= next_log:
                print(
                    f"t={env.d.time:5.2f}s  theta={np.rad2deg(angle):+7.2f} deg  "
                    f"cart={env.d.qpos[0]:+6.3f} m  force={env.d.ctrl[0]:+6.2f} N"
                )
                next_log += 0.5
            # After it has held upright for 10 seconds, hang it again.
            if upright_time >= 10.0:
                with viewer.lock():
                    obs = env.reset(theta=np.pi, explore=False)
                upright_time = 0.0
                next_log = 0.0
                viewer.sync()
            remaining = CONTROL_DT - (time.time() - started)
            if remaining > 0:
                time.sleep(remaining)
