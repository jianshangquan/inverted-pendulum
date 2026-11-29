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
MAX_EPISODE_STEPS = 500  # 10 seconds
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

    def reset(self, theta: float | None = None, explore: bool = True):
        mujoco.mj_resetData(self.m, self.d)
        if theta is None:
            theta = float(self.rng.uniform(-0.7, 0.7))
        if explore:
            self.d.qpos[0] = float(self.rng.uniform(-0.2, 0.2))
            self.d.qvel[:] = self.rng.uniform(-0.15, 0.15, size=2)
        else:
            self.d.qpos[0] = 0.0
            self.d.qvel[:] = 0.0
        self.d.qpos[1] = float(theta)
        self.step_count = 0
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
        # height is 0 hanging and 1 upright. Still poles near the top score higher
        # than a fast swing through upright.
        upright = (np.cos(angle) + 1.0) * 0.5
        near = np.exp(-0.5 * (angle / 0.25) ** 2)
        calm = np.exp(-0.5 * (omega / 1.5) ** 2)
        reward = upright + near * calm - 0.1 * cart * cart - 0.01 * command * command

        fell = abs(angle) > 1.0
        off_rail = abs(cart) > 1.25
        timed_out = self.step_count >= MAX_EPISODE_STEPS
        if fell or off_rail:
            reward -= 1.0
        return self.observation(), float(reward), bool(fell or off_rail), bool(timed_out and not fell and not off_rail), {
            "upright": float(upright),
        }
