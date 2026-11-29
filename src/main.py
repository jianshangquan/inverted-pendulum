"""သင် run တဲ့ ဖိုင်က ဒါပဲ။ ကျန်တာကို ဒီဖိုင်က ခေါ်တယ်။
This is the only file you run. It calls the others.

ဘာမှ မပေးရင် သင်တယ်။ train.py ကို ခေါ်တယ်။
With no extra words, it trains. That calls train.py.

--watch သို့မဟုတ် --play ဆိုရင် သင်ပြီးသား ကွန်ရက်ကို ပြတင်းထဲ ပြတယ်။
--watch or --play shows a trained network in the window.

--check ဆိုရင် ပြတင်းမဖွင့်ဘဲ အောင်သလား စစ်တယ်။
--check asks whether it succeeds, without a window.

--resume ဆိုရင် သိမ်းထားတဲ့ ကွန်ရက်ကနေ ဆက်သင်တယ်။
--resume keeps training from a saved network.

    python3 src/main.py
    mjpython src/main.py --watch
    python3 src/main.py --check

Mac မှာ ပြတင်းကို mjpython နဲ့ပဲ ဖွင့်လို့ရတယ်။
On a Mac the window only opens with mjpython.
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
    wants_a_window: bool = arguments.watch or arguments.play is not None
    if wants_a_window:
        saved_file: Path = arguments.save if arguments.play is None else arguments.play
        play(saved_file)
        return
    if arguments.check:
        network: ActorCritic
        observation_mean: np.ndarray
        observation_variance: np.ndarray
        network, observation_mean, observation_variance = load_policy(arguments.save)
        passed: bool = check_policy(network, observation_mean, observation_variance)
        if passed:
            raise SystemExit(0)
        raise SystemExit(1)
    train(arguments.steps, arguments.save, arguments.seed, arguments.resume)


if __name__ == "__main__":
    main()
