from __future__ import annotations

import numpy as np
import torch


def convert_to_observation_tensor(observation: np.ndarray, device: torch.device) -> torch.Tensor:
    """Turn one NumPy observation into a batch-1 float tensor for the network.

    Example shape: (5,) -> (1, 5)
    """
    # Move the observation onto the training device as float32.
    observation_as_tensor = torch.as_tensor(observation, dtype=torch.float32, device=device)
    # Add a batch dimension because the network expects shape (batch, features).
    return observation_as_tensor.unsqueeze(0)


def to_numpy_action(action_tensor: torch.Tensor) -> np.ndarray:
    """Turn a network action tensor back into a NumPy array for MuJoCo.

    Example shape: (1, 1) -> (1,)
    """
    # Detach from the graph, move to CPU, then drop the batch dimension.
    return action_tensor.detach().cpu().numpy()[0]
