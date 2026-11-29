"""Cart-pole scene and one simulation step.

The pole angle is 0 upright and positive when the pole leans toward +x.
The observation is cart position, cart velocity, sin(pole), cos(pole), pole rate.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent
XML = ROOT.parent / "3d-model" / "cartpole.xml"

PHYSICS_DT = 0.002
CONTROL_DT = 0.02
SUBSTEPS = int(round(CONTROL_DT / PHYSICS_DT))
MAX_EPISODE_STEPS = 750  # 15 seconds, long enough to swing up and hold
OBS_DIM = 5


def wrap(angle: float) -> float:
    return float((angle + np.pi) % (2 * np.pi) - np.pi)


class CartPoleEnv:
    """One cart-pole. Action is a force command in [-1, 1]."""

    def __init__(self, xml_path: Path = XML, seed: int = 0):
        self.m = mujoco.MjModel.from_xml_path(str(xml_path))
        self.d = mujoco.MjData(self.m)
        if abs(float(self.m.opt.timestep) - PHYSICS_DT) > 1e-9:
            raise RuntimeError(f"model timestep is {self.m.opt.timestep}, expected {PHYSICS_DT}")
        if self.m.nu != 1:
            raise RuntimeError(f"expected 1 actuator, model has {self.m.nu}")
        self.force = float(self.m.actuator_ctrlrange[0, 1])
        self.rng = np.random.default_rng(seed)
        self.obs_dim = OBS_DIM
        self.act_dim = 1
        self.step_count = 0
        self.caught = False

    def observation(self):
        angle = float(self.d.qpos[1])
        return np.array(
            [
                self.d.qpos[0],
                self.d.qvel[0],
                np.sin(angle),
                np.cos(angle),
                self.d.qvel[1],
            ],
            dtype=np.float32,
        )

    def reset(self, theta: float | None = None, explore: bool = True, cart: float | None = None, qvel=None):
        mujoco.mj_resetData(self.m, self.d)
        # Default training start is hanging down. Callers that pass theta, cart,
        # and qvel (the training schedule) set the state themselves.
        if theta is None:
            theta = np.pi
            if explore:
                theta += float(self.rng.uniform(-0.05, 0.05))
        if cart is None:
            cart = float(self.rng.uniform(-0.05, 0.05)) if explore else 0.0
        if qvel is None:
            qvel = self.rng.uniform(-0.05, 0.05, size=2) if explore else np.zeros(2)
        self.d.qpos[0] = float(cart)
        self.d.qvel[:] = np.asarray(qvel, dtype=np.float64)
        self.d.qpos[1] = float(theta)
        self.step_count = 0
        # A start that is already near the top has to be held. A hanging start
        # may swing freely until it first reaches the top.
        self.caught = abs(wrap(float(theta))) < 0.7
        mujoco.mj_forward(self.m, self.d)
        return self.observation()

    def step(self, action, perturb=None):
        command = float(np.clip(np.asarray(action, dtype=np.float64).reshape(-1)[0], -1.0, 1.0))
        self.d.ctrl[0] = command * self.force
        for _ in range(SUBSTEPS):
            if perturb is not None:
                self.d.xfrc_applied[:] = 0.0
                mujoco.mjv_applyPerturbPose(self.m, self.d, perturb, 0)
                mujoco.mjv_applyPerturbForce(self.m, self.d, perturb)
            mujoco.mj_step(self.m, self.d)
        self.step_count += 1

        angle = wrap(float(self.d.qpos[1]))
        cart = float(self.d.qpos[0])
        omega = float(self.d.qvel[1])
        # Height alone paid the policy for whipping over the top. Multiply by
        # how slowly the pole is moving, so the score stays near 0 until the
        # pole is both up and settling, and stays near 1 only while it holds.
        height = (np.cos(angle) + 1.0) * 0.5
        slow = np.exp(-0.5 * (omega / 2.5) ** 2)
        reward = height * slow - 0.02 * cart * cart - 0.001 * command * command
        if abs(cart) > 1.35:
            reward -= 0.5

        # Once the pole has been near upright, falling over ends the episode.
        # Continuing to swing through the top would otherwise keep scoring.
        if abs(angle) < 0.5:
            self.caught = True
        fallen = self.caught and abs(angle) > 1.0
        timed_out = self.step_count >= MAX_EPISODE_STEPS
        held = abs(angle) < np.deg2rad(15.0)
        return self.observation(), float(reward), bool(fallen), bool(timed_out), {
            "upright": float(height),
            "held": float(held),
        }
