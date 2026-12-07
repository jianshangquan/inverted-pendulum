from __future__ import annotations

import numpy as np
import torch

from config import ANGULAR_VELOCITY_SCALE, POSITION_SCALE, VELOCITY_SCALE


class ObservationValue:
    # One snapshot of the cart-pole state.
    #
    # We store the raw values from MuJoCo, then convert them into a
    # 5-number array that the neural network can understand.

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
        self.cart_position = float(cart_position)
        self.pole_angle = float(pole_angle)
        self.cart_velocity = float(cart_velocity)
        self.pole_angular_velocity = float(pole_angular_velocity)

    def to_array(self) -> np.ndarray:
        # Build the 5 network inputs:
        # 1) scaled cart position
        # 2) scaled cart velocity
        # 3) sin(pole angle)
        # 4) cos(pole angle)
        # 5) scaled pole spin speed
        #
        # Why sin/cos?
        # Angles wrap around (like a circle). sin/cos keep that circular
        # information without a sudden jump from +pi to -pi.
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
        # Lets NumPy treat ObservationValue like an array:
        # np.asarray(observation)
        array = self.to_array()
        if dtype is None:
            return array
        return array.astype(dtype)

    def to_tensor(self, device: torch.device) -> torch.Tensor:
        # Convert to a torch tensor with batch size 1.
        # Shape becomes (1, 5) instead of (5,).
        observation_as_tensor = torch.as_tensor(
            self.to_array(),
            dtype=torch.float32,
            device=device,
        )
        return observation_as_tensor.unsqueeze(0)
