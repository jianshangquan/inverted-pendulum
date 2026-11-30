from __future__ import annotations

import numpy as np
import torch


def to_numpy_action(action_tensor: torch.Tensor) -> np.ndarray:
    """Turn a network action tensor back into a NumPy array for MuJoCo.

    Example shape: (1, 1) -> (1,)
    """
    # Detach from the graph, move to CPU, then drop the batch dimension.
    return action_tensor.detach().cpu().numpy()[0]
