"""ကွန်ရက်မြင်တဲ့ ဂဏန်းတွေကို လှည်းတွန်းအားအဖြစ် ပြောင်းတယ်။
Turn the numbers the network sees into a cart push.

ပထမ ဂဏန်းတွေကို အရွယ်တူအောင် ညှိတယ်။ လှည်းက မီတာ၊ တိုင်က ရေဒီယံ၊ နှစ်ခုလုံး ကွန်ရက်အတွက် ၁ နား ရောက်အောင်။
First the numbers are scaled to a similar size. Cart position is in meters and the pole is in radians, and both should arrive near 1.

ကြည့်တဲ့အခါ ကျပန်းမထည့်ဘူး။ ပျမ်းမျှတွန်းအားကိုပဲ သုံးတယ်။
Watching does not add randomness. It uses only the average push.
"""

from __future__ import annotations

import numpy as np
import torch

from config import ACTION_COMMAND_LIMIT, NORMALIZED_OBSERVATION_EPSILON, NORMALIZED_OBSERVATION_LIMIT
from network import ActorCritic


def normalize(observation: np.ndarray, mean: np.ndarray, variance: np.ndarray) -> np.ndarray:
    """အခြေအနေကို ပျမ်းမျှ ၀၊ ကွဲလွဲမှု ၁ နား ပြန်ညှိပြီး အရမ်းကြီးရင် ညှပ်တယ်။
    Shift the observation toward mean 0 and variance 1, then clip extreme values.
    """
    observation_as_float: np.ndarray = np.asarray(observation, dtype=np.float64)
    centered: np.ndarray = observation_as_float - mean
    spread: np.ndarray = np.sqrt(variance + NORMALIZED_OBSERVATION_EPSILON)
    scaled: np.ndarray = centered / spread
    clipped: np.ndarray = np.clip(scaled, -NORMALIZED_OBSERVATION_LIMIT, NORMALIZED_OBSERVATION_LIMIT)
    return clipped.astype(np.float32)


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
    scaled_observation: np.ndarray = normalize(observation, mean, variance)
    with torch.no_grad():
        # သင်နေစဉ် ကွန်ရက်က Apple GPU ပေါ်မှာ ရှိတယ်။ စမ်းသပ်ဂဏန်းကို အဲဒီနေရာပို့ပြီး အဖြေကို CPU ပြန်ယူတယ်။
        # During training the network lives on the Apple GPU. Send the test numbers there, then bring the answer back to the CPU.
        network_device: torch.device = next(network.parameters()).device
        one_row: torch.Tensor = torch.as_tensor(scaled_observation, device=network_device).unsqueeze(0)
        mean_push: torch.Tensor = network.forward(one_row)[0]
        limited_push: torch.Tensor = mean_push.squeeze(0).clamp(-ACTION_COMMAND_LIMIT, ACTION_COMMAND_LIMIT)
        push: np.ndarray = limited_push.cpu().numpy()
    return np.asarray(push, dtype=np.float32)
