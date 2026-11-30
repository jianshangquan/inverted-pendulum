from __future__ import annotations

import numpy as np
import torch

from config import ANGULAR_VELOCITY_SCALE, POSITION_SCALE, VELOCITY_SCALE


class ObservationValue:
    """Build and hold the neural-network observation array.

    Objective: keep the exact same observation feature order as
    CartPoleEnv.get_observation(), but in a tiny class that stores only `array`.

    The array has five float32 values:

        [
            cart_position / POSITION_SCALE,
            cart_velocity / VELOCITY_SCALE,
            sin(pole_angle),
            cos(pole_angle),
            pole_angular_velocity / ANGULAR_VELOCITY_SCALE,
        ]
    """

    __slots__ = ("array",)

    def __init__(
        self,
        cart_position: float,
        pole_angle: float,
        cart_velocity: float,
        pole_angular_velocity: float,
    ) -> None:
        # Store only the final NumPy observation array. __slots__ prevents this
        # class from growing extra attributes by accident.
        self.array = np.array(
            [
                cart_position / POSITION_SCALE,
                cart_velocity / VELOCITY_SCALE,
                np.sin(pole_angle),
                np.cos(pole_angle),
                pole_angular_velocity / ANGULAR_VELOCITY_SCALE,
            ],
            dtype=np.float32,
        )

    def get_value(self) -> np.ndarray:
        """Return the five-value observation array."""
        return self.array

    def __array__(self, dtype: np.dtype | None = None) -> np.ndarray:
        """Let NumPy/Torch convert ObservationValue like a normal array."""
        if dtype is None:
            return self.array
        return self.array.astype(dtype)

    def to_tensor(self, device: torch.device) -> torch.Tensor:
        """Return a batch-1 Torch tensor for the network.

        Example shape: (5,) -> (1, 5)
        """
        observation_as_tensor = torch.as_tensor(self.array, dtype=torch.float32, device=device)
        return observation_as_tensor.unsqueeze(0)