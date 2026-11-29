"""လေ့ကျင့်၊ ဆက်လေ့ကျင့်၊ ပြန်ကြည့်၊ ဒါမှမဟုတ် ပြတင်းမပါ စစ်တဲ့ ဝင်ပေါက်။
Entry point for training, resuming, watching, or checking with no window.

    python3 src/main.py
    mjpython src/main.py --watch
    python3 src/main.py --check

macOS မှာ ပြတင်းကို mjpython နဲ့ ဖွင့်ရတယ်။ python3 နဲ့ မရဘူး။
On macOS the viewer has to be started with mjpython, not python3.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from config import CHECKPOINT_PATH, TRAINING_STEPS
from play import check_policy, play
from checkpoint import load_policy
from network import ActorCritic
from train import train


def main() -> None:
    """လေ့ကျင့်၊ ဆက်လေ့ကျင့်၊ ပြန်ကြည့်၊ ဒါမှမဟုတ် ပြတင်းမပါ စစ်တယ်။
    Train, resume, watch in the viewer, or check with no window.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description="Train or play a cart-pole PPO policy")
    parser.add_argument("--steps", type=int, default=TRAINING_STEPS, help="control steps to train")
    parser.add_argument("--save", type=Path, default=CHECKPOINT_PATH)
    parser.add_argument("--play", type=Path, default=None, help="checkpoint to run in the viewer")
    parser.add_argument("--watch", action="store_true", help="run the saved policy in the viewer")
    parser.add_argument("--check", action="store_true", help="run the saved policy with no window")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", type=Path, default=None, help="checkpoint to keep training")
    arguments: argparse.Namespace = parser.parse_args()
    if arguments.watch or arguments.play is not None:
        play(arguments.save if arguments.play is None else arguments.play)
    elif arguments.check:
        network: ActorCritic
        observation_mean: np.ndarray
        observation_variance: np.ndarray
        network, observation_mean, observation_variance = load_policy(arguments.save)
        passed: bool = check_policy(network, observation_mean, observation_variance)
        raise SystemExit(0 if passed else 1)
    else:
        train(arguments.steps, arguments.save, arguments.seed, arguments.resume)


if __name__ == "__main__":
    main()
