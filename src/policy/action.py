"""အခြေအနေကို လှည်းအားအမိန့်အဖြစ် ပြောင်းတယ်။
Turn an observation into a cart-force command.
"""

from __future__ import annotations

import numpy as np
import torch

from config import ACTION_COMMAND_LIMIT, NORMALIZED_OBSERVATION_EPSILON, NORMALIZED_OBSERVATION_LIMIT
from policy.network import ActorCritic


def normalize(observation: np.ndarray, mean: np.ndarray, variance: np.ndarray) -> np.ndarray:
    """အခြေအနေကို ပျမ်းမျှ ၀၊ ကွဲလွဲမှု ၁ နား ပြန်ညှိပြီး အရမ်းကြီးရင် ညှပ်တယ်။
    Shift the observation toward mean 0 and variance 1, then clip extreme values.
    """
    centered = (np.asarray(observation, dtype=np.float64) - mean) / np.sqrt(variance + NORMALIZED_OBSERVATION_EPSILON)
    return np.clip(centered, -NORMALIZED_OBSERVATION_LIMIT, NORMALIZED_OBSERVATION_LIMIT).astype(np.float32)


def deterministic_action(
    network: ActorCritic,
    observation: np.ndarray,
    mean: np.ndarray,
    variance: np.ndarray,
) -> np.ndarray:
    """ကျပန်းမထည့်ဘဲ ပျမ်းမျှအားကို -၁ နဲ့ ၁ ကြား ပြန်ပေးတယ်။
    Return the mean force command in -1 to 1, with no random noise.

    ပြန်ကြည့်မှု၊ အကဲဖြတ်၊ စစ်ဆေးမှုက ဒီအားကို သုံးတယ်။
    Playback, evaluation, and the headless check use this action.
    """
    normalized_observation = normalize(observation, mean, variance)
    with torch.no_grad():
        observation_tensor = torch.as_tensor(normalized_observation).unsqueeze(0)
        action = network.forward(observation_tensor)[0].squeeze(0).clamp(-ACTION_COMMAND_LIMIT, ACTION_COMMAND_LIMIT).numpy()
    return np.asarray(action, dtype=np.float32)
