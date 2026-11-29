"""လေ့ကျင့်မှုက သုံးမယ့် ပရိုဆက်ဆာကို ရွေးတယ်။
Choose the processor used for training.

NVIDIA GPU ရှိရင် CUDA၊ Apple GPU ရှိရင် MPS၊ မရှိရင် CPU။
CUDA when an NVIDIA GPU is present, Apple MPS otherwise, and CPU when neither is available.

သိမ်းထားတဲ့ မော်ဒယ်ကို ပြန်ဖွင့်တာက CPU ပေါ်မှာ ဆက်လုပ်တယ်။
Loading a saved checkpoint still runs on the CPU.
"""

from __future__ import annotations

import torch


def training_device() -> torch.device:
    """ရနိုင်တဲ့ အမြန်ဆုံး ပရိုဆက်ဆာကို ပြန်ပေးတယ်။
    Return the fastest processor that is available.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
