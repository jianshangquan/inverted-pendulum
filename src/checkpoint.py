from __future__ import annotations

from pathlib import Path

import torch

from network import ActorCritic


def save_checkpoint(path: Path, network: ActorCritic) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(network.state_dict(), path)


def load_checkpoint(path: Path, device: torch.device) -> ActorCritic:
    network = ActorCritic().to(device)
    state_dict = torch.load(path, map_location=device)
    network.load_state_dict(state_dict)
    network.eval()
    return network
