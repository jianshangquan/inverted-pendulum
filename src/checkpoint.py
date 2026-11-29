"""သင်ထားတဲ့ ကွန်ရက်ကို ဖိုင်တစ်ဖိုင်အဖြစ် သိမ်းတယ်၊ ပြန်ဖွင့်တယ်။
Save the trained network to one file, and load it back.

ဖိုင်အမည်က output/cartpole.pt။ အထဲမှာ ကွန်ရက်အလေးချိန်နဲ့ အခြေအနေ ပျမ်းမျှ၊ ပျံ့နှံ့မှု ပါတယ်။
The file is output/cartpole.pt. Inside it are the network weights, plus the average and the spread of the five observed numbers.

ဖိုင်ထဲက အမည်တိုတွေကို မပြောင်းဘူး။ အဟောင်းဖိုင်ကို ဖွင့်လို့ရအောင်။
The short names inside the file stay as they are, so an older save still opens.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from network import ActorCritic


def save_checkpoint(
    path: Path,
    network: ActorCritic,
    observation_mean: np.ndarray,
    observation_variance: np.ndarray,
    observation_size: int,
    action_size: int,
) -> None:
    """ကွန်ရက်အလေးချိန်နဲ့ အခြေအနေစာရင်းကို ဖိုင်တစ်ဖိုင်ထဲ သိမ်းတယ်။
    Write the network weights and the observation statistics into one file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "net": network.state_dict(),
            "obs_mean": observation_mean,
            "obs_var": observation_variance,
            "obs_dim": observation_size,
            "act_dim": action_size,
        },
        path,
    )


def load_policy(checkpoint: Path | str) -> tuple[ActorCritic, np.ndarray, np.ndarray]:
    """မော်ဒယ်ဖိုင်ကနေ ကွန်ရက်၊ ပျမ်းမျှ၊ ကွဲလွဲမှုကို ပြန်ယူတယ်။
    Load the network, observation mean, and observation variance from a checkpoint.

    ဖိုင်မရှိရင် လေ့ကျင့်အရင်လုပ်ဖို့ ပြောပြီး ရပ်တယ်။
    A missing file stops the program and says to train before watching.
    """
    checkpoint_file: Path = Path(checkpoint).expanduser().resolve()
    file_exists: bool = checkpoint_file.is_file()
    if not file_exists:
        raise SystemExit(f"no checkpoint at {checkpoint_file} — train first, then watch")
    saved: dict = torch.load(checkpoint_file, map_location="cpu", weights_only=False)
    observation_size: int = int(saved["obs_dim"])
    action_size: int = int(saved["act_dim"])
    network: ActorCritic = ActorCritic(observation_size, action_size)
    weights: dict = saved["net"]
    # အဟောင်းဖိုင်က log_std လို့ သိမ်းထားတယ်။ အခုနာမည်ကို ပြန်ပြောင်းပေးတယ်။
    # Older files stored this weight as log_std. Rename it to the current name.
    if "log_std" in weights and "log_standard_deviation" not in weights:
        weights["log_standard_deviation"] = weights.pop("log_std")
    network.load_state_dict(weights)
    network.eval()
    print(f"loaded {checkpoint_file}")
    observation_mean = np.asarray(saved["obs_mean"], dtype=np.float64)
    observation_variance = np.asarray(saved["obs_var"], dtype=np.float64)
    return network, observation_mean, observation_variance
