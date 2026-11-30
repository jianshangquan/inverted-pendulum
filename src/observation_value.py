from __future__ import annotations

import numpy as np
import torch

from config import ANGULAR_VELOCITY_SCALE, POSITION_SCALE, VELOCITY_SCALE


class ObservationValue:
    """Store raw cart-pole values and build the neural-network observation.

    Objective: keep the exact same observation feature order as
    CartPoleEnv.get_observation(), while also keeping the original raw values
    available for reward/debug logic.

    to_array() returns five float32 values:

        [
            cart_position / POSITION_SCALE,
            cart_velocity / VELOCITY_SCALE,
            sin(pole_angle),
            cos(pole_angle),
            pole_angular_velocity / ANGULAR_VELOCITY_SCALE,
        ]
    """

    __slots__ = (
        "cart_position",
        "pole_angle",
        "cart_velocity",
        "pole_angular_velocity",
    )

    def __init__(
        self,
        cart_position: float,
        pole_angle: float,
        cart_velocity: float,
        pole_angular_velocity: float,
    ) -> None:
        # Store raw physical values first. These are easy to understand:
        # cart position, raw pole angle, cart velocity, and pole angular speed.
        self.cart_position = float(cart_position)
        self.pole_angle = float(pole_angle)
        self.cart_velocity = float(cart_velocity)
        self.pole_angular_velocity = float(pole_angular_velocity)

    def to_array(self) -> np.ndarray:
        """Return the five-value observation array for the neural network."""
        # Convert raw physical values into the exact feature format the network
        # expects. Position and velocities are scaled; pole angle is represented
        # by sin/cos so the network sees a smooth circular angle.
        return np.array(
            [
                self.cart_position / POSITION_SCALE,
                self.cart_velocity / VELOCITY_SCALE,
                np.sin(self.pole_angle),
                np.cos(self.pole_angle),
                self.pole_angular_velocity / ANGULAR_VELOCITY_SCALE,
            ],
            dtype=np.float32,
        )

    def __array__(self, dtype: np.dtype | None = None) -> np.ndarray:
        """Let NumPy/Torch convert ObservationValue like a normal array."""
        array = self.to_array()
        if dtype is None:
            return array
        return array.astype(dtype)

    def to_tensor(self, device: torch.device) -> torch.Tensor:
        """Return a batch-1 Torch tensor for the network.

        Example shape: (5,) -> (1, 5)
        """
        observation_as_tensor = torch.as_tensor(self.to_array(), dtype=torch.float32, device=device)
        return observation_as_tensor.unsqueeze(0)