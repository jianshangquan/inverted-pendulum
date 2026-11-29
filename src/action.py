from __future__ import annotations

import numpy as np
import torch


def observation_tensor(observation: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(observation, dtype=torch.float32, device=device).unsqueeze(0)


def to_numpy_action(action: torch.Tensor) -> np.ndarray:
    return action.detach().cpu().numpy()[0]
