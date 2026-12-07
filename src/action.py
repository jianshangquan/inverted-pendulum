from __future__ import annotations

import numpy as np
import torch


def to_numpy_action(action_tensor: torch.Tensor) -> np.ndarray:
    # The network outputs a torch tensor on GPU/CPU.
    # MuJoCo needs a normal NumPy array on CPU.
    #
    # Steps:
    # 1) detach()  -> stop tracking gradients
    # 2) cpu()     -> move to CPU if needed
    # 3) numpy()   -> convert to NumPy
    # 4) [0]       -> remove the batch dimension
    return action_tensor.detach().cpu().numpy()[0]
