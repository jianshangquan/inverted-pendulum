"""Pump a hanging pole up to the angle the learned policy can hold.

The policy is trained from a lean. Past about 57 degrees it no longer has a
move that stands the pole up, so this energy pump runs until the pole is near
upright and slow, then the policy takes over.
"""

from __future__ import annotations

import mujoco
import numpy as np

from env import wrap

# u = K_ENERGY * (E - E_up) * omega * cos(theta), plus a soft spring on the cart.
# Tuned on 3d-model/cartpole.xml.
K_ENERGY = 18.0
K_CART = 3.0
K_CART_D = 2.2
CATCH_ANGLE = 0.40
CATCH_RATE = 2.5
FALL_ANGLE = 1.0


class SwingUp:
    def __init__(self, model: mujoco.MjModel):
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pole")
        self.mass = float(model.body_mass[body])
        self.lc = float(model.body_ipos[body, 2])
        self.inertia = float(model.body_inertia[body, 1] + self.mass * self.lc * self.lc)
        self.gravity = float(-model.opt.gravity[2])
        self.energy_up = self.mass * self.gravity * self.lc
        self.balancing = True

    def reset(self, theta: float):
        self.balancing = abs(wrap(theta)) < FALL_ANGLE

    def action(self, data: mujoco.MjData, policy_action: np.ndarray, force_limit: float) -> np.ndarray:
        theta = wrap(float(data.qpos[1]))
        omega = float(data.qvel[1])
        if abs(theta) < CATCH_ANGLE and abs(omega) < CATCH_RATE:
            self.balancing = True
        elif abs(theta) > FALL_ANGLE:
            self.balancing = False
        if self.balancing:
            return policy_action
        energy = 0.5 * self.inertia * omega * omega + self.mass * self.gravity * self.lc * np.cos(theta)
        pump = K_ENERGY * (energy - self.energy_up) * omega * np.cos(theta)
        center = -K_CART * float(data.qpos[0]) - K_CART_D * float(data.qvel[0])
        command = float(np.clip(pump + center, -force_limit, force_limit))
        return np.array([command / force_limit], dtype=np.float32)
