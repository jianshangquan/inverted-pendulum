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
    """Recover from a lean and finish upright, without leaving the rail."""
    env = CartPoleEnv(seed=1)
    ok = True
    for degrees in (20.0, -20.0, 40.0):
        angles, carts, ended = rollout_policy(env, net, mean, var, np.deg2rad(degrees), 8.0)
        held, final_angle, final_cart, ended = describe_rollout(
            f"balance {degrees:+.0f} deg", angles, carts, ended, None
        )
        if ended or held < 0.65 or abs(final_angle) > 12.0 or abs(final_cart) > 0.35:
            ok = False
    print(f"check: {'ok' if ok else 'failed'}")
    return ok


def preview_policy(net, obs_mean, obs_var, update: int):
    """Show the current policy for one lean recovery, then return to training."""
    if not _viewer_available():
        return
    import mujoco.viewer

    env = CartPoleEnv(seed=10_000 + update)
    obs = env.reset(theta=np.deg2rad(20.0), explore=False)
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

    Double-click the pole, then Ctrl-right-drag to pull it. The policy keeps
    running, including after the pole is tipped over.
    """
    import mujoco.viewer

    net, mean, var = load_policy(checkpoint)
    env = CartPoleEnv(seed=0)
    demos = (np.deg2rad(20.0), np.deg2rad(-30.0), np.deg2rad(40.0))
    demo = 0
    obs = env.reset(theta=demos[demo], explore=False)
    print("Drag the pole: double-click it, then Ctrl-right-drag.")
    with mujoco.viewer.launch_passive(env.m, env.d) as viewer:
        _frame_camera(viewer)
        next_log = 0.0
        while viewer.is_running():
            started = time.time()
            with viewer.lock():
                dragging = int(viewer.perturb.active) != 0
                obs, _, _, truncated, _ = env.step(
                    deterministic_action(net, obs, mean, var),
                    perturb=viewer.perturb,
                )
            viewer.sync()
            angle = wrap(float(env.d.qpos[1]))
            if env.d.time >= next_log:
                print(
                    f"t={env.d.time:5.2f}s  theta={np.rad2deg(angle):+7.2f} deg  "
                    f"cart={env.d.qpos[0]:+6.3f} m  force={env.d.ctrl[0]:+6.2f} N"
                )
                next_log += 0.5
            # A settled pole cycles to the next lean. A drag, or a pole you
            # pulled over, is left where it is so the policy can answer it.
            if truncated and not dragging and abs(angle) < np.deg2rad(25.0):
                demo = (demo + 1) % len(demos)
                with viewer.lock():
                    obs = env.reset(theta=demos[demo], explore=False)
                next_log = 0.0
                viewer.sync()
            remaining = CONTROL_DT - (time.time() - started)
            if remaining > 0:
                time.sleep(remaining)
