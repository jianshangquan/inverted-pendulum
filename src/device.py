"""သင်တဲ့အခါ ဘယ်ချစ်ပ်ကို သုံးမလဲ ရွေးတယ်။
Choose which chip does the training math.

NVIDIA GPU ရှိရင် အဲဒါ။ Apple ကွန်ပျူတာဆိုရင် Apple GPU။ မရှိရင် ပုံမှန် CPU။
An NVIDIA GPU is used when the computer has one. An Apple computer uses its GPU. Otherwise the normal CPU is used.

သိမ်းထားတဲ့ ကွန်ရက်ကို ပြန်ဖွင့်ကြည့်တာက CPU ပေါ်မှာ လုပ်တယ်။ သင်တာနဲ့ ကြည့်တာ ချစ်ပ်မတူနိုင်တယ်။
Watching a saved network still runs on the CPU. Training and watching can use different chips.
"""

from __future__ import annotations

import torch


class Device:
    @staticmethod
    def training_device() -> torch.device:
        """ရနိုင်တဲ့ အမြန်ဆုံး ပရိုဆက်ဆာကို ပြန်ပေးတယ်။
        Return the fastest processor that is available.
        """
        has_nvidia_gpu: bool = torch.cuda.is_available()
        if has_nvidia_gpu:
            return torch.device("cuda")
        has_apple_gpu: bool = torch.backends.mps.is_available()
        if has_apple_gpu:
            return torch.device("mps")
        return torch.device("cpu")
