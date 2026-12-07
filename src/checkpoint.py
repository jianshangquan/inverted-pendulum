from __future__ import annotations

from pathlib import Path

import torch

from network import ActorCriticNetwork


class Checkpoint:
    # Saves and loads the trained network weights to a .pt file.

    def __init__(self, checkpoint_path: Path) -> None:
        self.checkpoint_path = checkpoint_path

    def save(self, network: ActorCriticNetwork) -> None:
        # Make sure the output folder exists, then write the weights.
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(network.state_dict(), self.checkpoint_path)

    def load(self, device: torch.device) -> ActorCriticNetwork:
        # Create an empty network, fill it with saved weights, then use eval mode.
        network = ActorCriticNetwork().to(device)
        saved_weights = torch.load(self.checkpoint_path, map_location=device)
        network.load_state_dict(saved_weights)
        network.eval()
        return network
