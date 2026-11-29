from __future__ import annotations

from pathlib import Path

import torch

from network import ActorCritic


def save_checkpoint(checkpoint_path: Path, network: ActorCritic) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(network.state_dict(), checkpoint_path)


def load_checkpoint(checkpoint_path: Path, device: torch.device) -> ActorCritic:
    network = ActorCritic().to(device)
    saved_weights = torch.load(checkpoint_path, map_location=device)
    network.load_state_dict(saved_weights)
    network.eval()
    return network
