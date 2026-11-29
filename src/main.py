from __future__ import annotations

import argparse
from pathlib import Path

import torch

from checkpoint import load_checkpoint
from device import training_device
from config import CHECKPOINT_PATH, SEED, TOTAL_TIMESTEPS
from play import check_policy, play_policy
from train import train


def parse_args() -> argparse.Namespace:
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("--resume", type=Path, default=None)
    argument_parser.add_argument("--play", type=Path, default=None)
    argument_parser.add_argument("--watch", action="store_true")
    argument_parser.add_argument("--check", action="store_true")
    argument_parser.add_argument("--steps", type=int, default=TOTAL_TIMESTEPS)
    argument_parser.add_argument("--seed", type=int, default=SEED)
    return argument_parser.parse_args()


def main() -> None:
    command_line_arguments = parse_args()
    # Playback/check stay on CPU. Training uses the fastest available chip.
    playback_device = torch.device("cpu")
    selected_training_device = training_device()

    if command_line_arguments.check:
        checkpoint_path = command_line_arguments.resume or CHECKPOINT_PATH
        network = load_checkpoint(checkpoint_path, playback_device)
        check_policy(network, playback_device)
        return

    if command_line_arguments.play is not None or command_line_arguments.watch:
        checkpoint_path = (
            command_line_arguments.play
            or command_line_arguments.resume
            or CHECKPOINT_PATH
        )
        network = load_checkpoint(checkpoint_path, playback_device)
        play_policy(network, playback_device)
        return

    initial_network = None
    if command_line_arguments.resume is not None:
        initial_network = load_checkpoint(
            command_line_arguments.resume,
            selected_training_device,
        )

    train(
        total_timesteps=command_line_arguments.steps,
        seed=command_line_arguments.seed,
        checkpoint_path=CHECKPOINT_PATH,
        initial_network=initial_network,
    )


if __name__ == "__main__":
    main()
