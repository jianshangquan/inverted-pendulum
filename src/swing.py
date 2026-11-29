"""လက်နဲ့ ရေးထားတဲ့ လွှဲတင်နည်း။ ကွန်ရက်က သင်ထားတာ မဟုတ်ဘူး။
A swing-up written by hand. The network did not learn this.

လှည်းကို အရှေ့နောက် လွှဲပြီး တိုင်ကို ချိန်သီးလို တင်တယ်။ အပေါ်နား ရောက်ပြီး နှေးရင် ကွန်ရက်ကို လွှဲပေးတယ်။
The cart rocks back and forth and pumps the pole up like a swing. Once the pole is near the top and slow, the learned network takes over.

make train နဲ့ make watch က ဒီဖိုင်ကို မခေါ်ဘူး။ ကွန်ရက်က အောက်ကနေ ကိုယ်တိုင် လွှဲတက်ရတယ်။
make train and make watch do not call this file. The network has to swing up by itself.

အမိန့် = ENERGY_GAIN × (စွမ်းအင် − အပေါ်စွမ်းအင်) × တိုင်နှုန်း × cos(တိုင်ထောင့်)၊ လှည်းကို အလယ်ပြန်ဆွဲတဲ့ စပရင်လေး ထပ်တယ်။
command = ENERGY_GAIN * (energy - upright_energy) * pole_rate * cos(pole_angle),
plus a soft spring that pulls the cart back to the middle. Tuned on 3d-model/cartpole.xml.
"""

from __future__ import annotations

import mujoco
import numpy as np

from config import (
    CART_POSITION_GAIN,
    CART_VELOCITY_GAIN,
    CATCH_ANGLE,
    CATCH_POLE_RATE,
    ENERGY_GAIN,
    FALL_ANGLE,
)
from env import wrap


class SwingUp:
    """လက်ရေးစွမ်းအင်လွှဲတင်။ အပေါ်နား နှေးရင် မူဝါဒအားကို ပြန်ပေးတယ်။
    Hand-written energy swing-up. Returns the policy action once the pole is near upright and slow.
    """

    # တိုင်ဒြပ်ထု၊ ကီလိုဂရမ်။
    # Pole mass in kilograms.
    mass: float
    # ပင်လယ်ကနေ ဒြပ်ထုဗဟိုအကွာ၊ မီတာ။ ကိုယ်ထည်ထဲ z။
    # Distance from the pivot to the center of mass, in meters. The body's z offset.
    center_of_mass_distance: float
    # ပင်လယ်ပတ် အင်နားရှား။
    # Inertia about the pivot.
    inertia: float
    # ဒြပ်ဆွဲအား အရွယ်၊ မီတာ/စက္ကန့်²။
    # Gravity magnitude in meters per second squared.
    gravity: float
    # အပေါ်မှာ ငြိမ်နေတဲ့ စွမ်းအင်။ လွှဲတင်က ဒီတန်ဖိုးကို ချိန်တယ်။
    # Energy of a pole resting upright. The pump aims at this value.
    upright_energy: float
    # မှန်ရင် မူဝါဒက ကိုင်တယ်။ မှားရင် စွမ်းအင်လွှဲတင်က ကိုင်တယ်။
    # True while the policy is holding. False while the energy pump is swinging.
    balancing: bool

    def __init__(self, model: mujoco.MjModel) -> None:
        """တိုင်ဒြပ်ထု၊ အလယ်အကွာ၊ အပေါ်စွမ်းအင်ကို မော်ဒယ်က ဖတ်တယ်။
        Read the pole mass, center distance, and upright energy from the model.
        """
        pole_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pole")
        self.mass = float(model.body_mass[pole_body])
        self.center_of_mass_distance = float(model.body_ipos[pole_body, 2])
        spin_of_the_body: float = float(model.body_inertia[pole_body, 1])
        spin_from_the_offset: float = self.mass * self.center_of_mass_distance * self.center_of_mass_distance
        self.inertia = spin_of_the_body + spin_from_the_offset
        self.gravity = float(-model.opt.gravity[2])
        self.upright_energy = self.mass * self.gravity * self.center_of_mass_distance
        self.balancing = True

    def reset(self, pole_angle: float) -> None:
        """အပေါ်နားက စရင် မူဝါဒကိုင်တယ်။ အောက်က စရင် လွှဲတင်က စကိုင်တယ်။
        A start near upright lets the policy hold. A hanging start lets the pump swing.
        """
        self.balancing = abs(wrap(pole_angle)) < FALL_ANGLE

    def action(self, data: mujoco.MjData, policy_action: np.ndarray, force_limit: float) -> np.ndarray:
        """မူဝါဒအား ဒါမှမဟုတ် လွှဲတင်အားကို -၁ နဲ့ ၁ ကြား ပြန်ပေးတယ်။
        Return either the policy action or the pump action, in -1 to 1.

        ထောင့်သေးပြီး နှေးရင် မူဝါဒကို လွှဲတယ်။ ပြုတ်ကျရင် လွှဲတင်ကို ပြန်ပေးတယ်။
        A small, slow angle hands control to the policy. Falling past the catch angle restarts the pump.
        """
        pole_angle = wrap(float(data.qpos[1]))
        pole_rate = float(data.qvel[1])
        if abs(pole_angle) < CATCH_ANGLE and abs(pole_rate) < CATCH_POLE_RATE:
            self.balancing = True
        elif abs(pole_angle) > FALL_ANGLE:
            self.balancing = False
        if self.balancing:
            return policy_action
        # အရွေ့စွမ်းအင် ပေါင်း အမြင့်စွမ်းအင်။ အပေါ်စွမ်းအင်ထက် နည်းရင် ဆွဲတင်၊ များရင် နှေးအောင် ဆွဲတယ်။
        # Kinetic energy plus height energy. Below the upright energy the cart pumps;
        # above it, the cart slows the pole.
        kinetic_energy: float = 0.5 * self.inertia * pole_rate * pole_rate
        height_energy: float = self.mass * self.gravity * self.center_of_mass_distance * float(np.cos(pole_angle))
        energy: float = kinetic_energy + height_energy
        energy_gap: float = energy - self.upright_energy
        pump: float = ENERGY_GAIN * energy_gap * pole_rate * float(np.cos(pole_angle))
        cart_position: float = float(data.qpos[0])
        cart_velocity: float = float(data.qvel[0])
        pull_toward_center: float = -CART_POSITION_GAIN * cart_position - CART_VELOCITY_GAIN * cart_velocity
        force_in_newtons: float = float(np.clip(pump + pull_toward_center, -force_limit, force_limit))
        force_from_minus_one_to_one: float = force_in_newtons / force_limit
        return np.array([force_from_minus_one_to_one], dtype=np.float32)
