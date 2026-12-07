from __future__ import annotations

import torch


class Device:
    @staticmethod
    def training_device() -> torch.device:
        # Prefer the fastest device that exists on this computer.

        # 1) NVIDIA GPU
        has_nvidia_gpu = torch.cuda.is_available()
        if has_nvidia_gpu:
            return torch.device("cuda")

        # 2) Apple Silicon GPU
        has_apple_gpu = torch.backends.mps.is_available()
        if has_apple_gpu:
            return torch.device("mps")

        # 3) Normal CPU (always available)
        return torch.device("cpu")
