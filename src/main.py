from __future__ import annotations

import argparse
from pathlib import Path

import torch

from checkpoint import load_checkpoint
from config import CHECKPOINT_PATH, SEED, TOTAL_TIMESTEPS
from play import check_policy, play_policy
from train import train


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--play", type=Path, default=None)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--steps", type=int, default=TOTAL_TIMESTEPS)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cpu")

    if args.check:
        checkpoint_path = args.resume or CHECKPOINT_PATH
        network = load_checkpoint(checkpoint_path, device)
        check_policy(network, device)
        return

    if args.play is not None or args.watch:
        checkpoint_path = args.play or args.resume or CHECKPOINT_PATH
        network = load_checkpoint(checkpoint_path, device)
        play_policy(network, device)
        return

    initial_network = None
    if args.resume is not None:
        initial_network = load_checkpoint(args.resume, device)

    train(
        total_timesteps=args.steps,
        seed=args.seed,
        checkpoint_path=CHECKPOINT_PATH,
        initial_network=initial_network,
    )


if __name__ == "__main__":
    main()
