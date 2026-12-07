from __future__ import annotations

import argparse
from pathlib import Path

import torch

from checkpoint import Checkpoint
from config import CHECKPOINT_PATH, SEED, TOTAL_TIMESTEPS
from device import Device
from play import Play
from train import Train


def parse_args() -> argparse.Namespace:
    argument_parser = argparse.ArgumentParser(
        description="Train or play the cart-pole PPO policy."
    )
    argument_parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Load this checkpoint and continue training.",
    )
    argument_parser.add_argument(
        "--play",
        type=Path,
        default=None,
        help="Load this checkpoint and open the MuJoCo viewer.",
    )
    argument_parser.add_argument(
        "--watch",
        action="store_true",
        help="Open the viewer using --resume or the default checkpoint.",
    )
    argument_parser.add_argument(
        "--check",
        action="store_true",
        help="Run a short quiet evaluation and print the score.",
    )
    argument_parser.add_argument(
        "--steps",
        type=int,
        default=TOTAL_TIMESTEPS,
        help="Total control steps for training.",
    )
    argument_parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help="Random seed.",
    )
    return argument_parser.parse_args()


def main() -> None:
    args = parse_args()
    playback_device = torch.device("cpu")
    training_device = Device.training_device()

    # Mode 1: quiet score check
    if args.check:
        checkpoint = Checkpoint(args.resume or CHECKPOINT_PATH)
        network = checkpoint.load(playback_device)
        Play(network, playback_device).check()
        return

    # Mode 2: watch the policy in the MuJoCo viewer
    if args.play is not None or args.watch:
        checkpoint_path = args.play or args.resume or CHECKPOINT_PATH
        checkpoint = Checkpoint(checkpoint_path)
        network = checkpoint.load(playback_device)
        Play(network, playback_device).run()
        return

    # Mode 3: train (optionally resume from a checkpoint)
    initial_network = None
    if args.resume is not None:
        initial_network = Checkpoint(args.resume).load(training_device)

    trainer = Train(
        total_timesteps=args.steps,
        seed=args.seed,
        checkpoint_path=CHECKPOINT_PATH,
        initial_network=initial_network,
    )
    trainer.run()


if __name__ == "__main__":
    main()
