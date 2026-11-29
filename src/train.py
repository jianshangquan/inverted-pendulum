"""PPO နဲ့ လှည်း-တိုင်ကို လေ့ကျင့်တယ်။
Train a cart-pole inverted pendulum with PPO.

မြင်ကွင်းက 3d-model/cartpole.xml။ လှည်း-တိုင်က env.py၊ ကွန်ရက်က policy/၊ ပြန်ကြည့်တာက play.py။
The scene is 3d-model/cartpole.xml. The cart-pole lives in env.py, the network
in policy/, and playback in play.py.

အပိုင်းတိုင်း တိုင်က အောက်က စတယ်။ မူဝါဒက အပေါ်တင်ပြီး ကိုင်ထားတဲ့ လှည်းအားကို သင်တယ်။
Every episode starts with the pole hanging straight down. The policy learns a
cart force that swings it up and holds it there for the rest of the episode.

တိုင်မြန်ရင် ဆု ၀ နီးတယ်။ အပေါ်ရောက်ပြီး ငြိမ်မှ ဆုတက်တယ်။
Reward stays near zero while the pole is moving fast, and rises only while the
pole is upright and settling.

အရင် အပေါ်နားက ကိုင်ထားမှုကို လေ့ကျင့်ပြီးမှ စထောင့်ကို ကျယ်စေတယ်။ နောက်ဆုံးမှာ အပိုင်းတိုင်း အောက်က စတယ်။
Training first practices holding a pole that is already near upright, then
widens the starting angle until every episode begins hanging down.

မော်ဒယ်ကို output/cartpole.pt မှာ သိမ်းတယ်။ လေ့ကျင့်မှုက terminal မှာ ပုံနှိပ်တယ်။ ပြန်ကြည့်ရင် MuJoCo ပြတင်းပေါ်တယ်။
The checkpoint is output/cartpole.pt. Training prints to the terminal.
Playback opens the MuJoCo viewer:

    python3 src/train.py
    mjpython src/train.py --watch
    python3 src/train.py --check

macOS မှာ ပြတင်းကို mjpython နဲ့ ဖွင့်ရတယ်။ python3 နဲ့ မရဘူး။
On macOS the viewer has to be started with mjpython, not python3.
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import TypedDict

import numpy as np
import torch
from torch import nn

from config import (
    ADVANTAGE_EPSILON,
    BALANCE_ANGLE_SPREAD,
    BALANCE_POLE_RATE_SPREAD,
    BALANCE_STEPS,
    CHECKPOINT_PATH,
    CLIP_RANGE,
    CONTROL_TIMESTEP,
    DISCOUNT,
    ENTROPY_COEFFICIENT,
    EVALUATION_HANG_SECONDS,
    EVALUATION_LEAN_ANGLE,
    EVALUATION_LEAN_SECONDS,
    EVALUATION_TAIL_SECONDS,
    GAE_LAMBDA,
    GRADIENT_CLIP,
    HANG_SCORE_WEIGHT,
    HANGING_ANGLE_NOISE,
    HANGING_POLE_RATE_SPREAD,
    HOLD_PRACTICE_PROBABILITY,
    INITIAL_OBSERVATION_COUNT,
    LEAN_SCORE_WEIGHT,
    LEARNING_RATE,
    LOG_STANDARD_DEVIATION_MAXIMUM,
    LOG_STANDARD_DEVIATION_MINIMUM,
    MINIBATCH_SIZE,
    OPTIMIZATION_EPOCHS,
    PREVIEW_INTERVAL,
    RECENT_EPISODE_COUNT,
    RESUME_OBSERVATION_COUNT,
    ROLLOUT_SIZE,
    SAVE_INTERVAL,
    TRAINING_CART_POSITION_SPREAD,
    TRAINING_CART_VELOCITY_SPREAD,
    TRAINING_STEPS,
    VALUE_LOSS_COEFFICIENT,
    WIDEN_STEPS,
)
from env import CartPoleEnv
from play import check_policy, play, preview_policy, rollout_policy, upright_fraction
from policy import ActorCritic, load_policy, normalize, save_checkpoint


def _running_stats_update(
    mean: np.ndarray,
    variance: np.ndarray,
    count: float,
    batch: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """အခြေအနေ ပျမ်းမျှနဲ့ ကွဲလွဲမှုကို အသစ်တွေနဲ့ ပေါင်းတယ်။
    Fold a new batch of observations into the running mean and variance.
    """
    batch_mean = batch.mean(axis=0)
    batch_variance = batch.var(axis=0)
    batch_count = batch.shape[0]
    delta = batch_mean - mean
    total = count + batch_count
    new_mean = mean + delta * batch_count / total
    existing_sum_of_squares = variance * count
    batch_sum_of_squares = batch_variance * batch_count
    combined_sum_of_squares = existing_sum_of_squares + batch_sum_of_squares + delta**2 * count * batch_count / total
    return new_mean, combined_sum_of_squares / total, total


def schedule_name(completed_steps: int) -> str:
    """အခု အဆင့်အမည်။ အပေါ်နား၊ ကျယ်နေ၊ ဒါမှမဟုတ် အောက်က စ။
    Name of the current phase: near upright, widening, or hanging down.

    အပေါ်က ကိုင်တတ်မှ အောက်က လွှဲတက်တာ သင်လို့ရတယ်။
    The pole only learns to stay up if it practices from near the top first.
    After that, the starting angle widens until every episode begins hanging down.
    """
    if completed_steps < BALANCE_STEPS:
        return "near upright"
    if completed_steps < BALANCE_STEPS + WIDEN_STEPS:
        return "widening"
    return "hanging down"


def sample_start(random_generator: np.random.Generator, completed_steps: int) -> tuple[float, float, np.ndarray]:
    """အပိုင်းတစ်ခုအတွက် တိုင်ထောင့်၊ လှည်းတည်နေရာ၊ အဆစ်နှုန်း။
    Pole angle, cart position, and joint rates for one training episode.

    အစပိုင်းက အပေါ်နားက စတယ်။ အလယ်မှာ တစ်ခါတလေ အပေါ်နား၊ ကျန်တာ ကျယ်လာတယ်။
    နောက်ဆုံးအဆင့်မှာ အပိုင်းတိုင်း အောက်က စတယ်။
    Early episodes start near upright. During widening, some still start there
    while the rest spread toward hanging. After that, every episode starts down.
    """
    practicing_hold = completed_steps < BALANCE_STEPS or (
        completed_steps < BALANCE_STEPS + WIDEN_STEPS and random_generator.random() < HOLD_PRACTICE_PROBABILITY
    )
    if practicing_hold:
        pole_angle = float(random_generator.uniform(-BALANCE_ANGLE_SPREAD, BALANCE_ANGLE_SPREAD))
        pole_rate = float(random_generator.uniform(-BALANCE_POLE_RATE_SPREAD, BALANCE_POLE_RATE_SPREAD))
    elif completed_steps < BALANCE_STEPS + WIDEN_STEPS:
        blend = (completed_steps - BALANCE_STEPS) / WIDEN_STEPS
        spread = BALANCE_ANGLE_SPREAD + blend * (np.pi - BALANCE_ANGLE_SPREAD)
        pole_angle = float(random_generator.uniform(-spread, spread))
        pole_rate = float(random_generator.uniform(-BALANCE_POLE_RATE_SPREAD, BALANCE_POLE_RATE_SPREAD))
    else:
        pole_angle = float(np.pi + random_generator.uniform(-HANGING_ANGLE_NOISE, HANGING_ANGLE_NOISE))
        pole_rate = float(random_generator.uniform(-HANGING_POLE_RATE_SPREAD, HANGING_POLE_RATE_SPREAD))
    cart_position = float(random_generator.uniform(-TRAINING_CART_POSITION_SPREAD, TRAINING_CART_POSITION_SPREAD))
    cart_velocity = float(random_generator.uniform(-TRAINING_CART_VELOCITY_SPREAD, TRAINING_CART_VELOCITY_SPREAD))
    joint_velocity = np.array([cart_velocity, pole_rate], dtype=np.float64)
    return pole_angle, cart_position, joint_velocity


class _Best(TypedDict):
    """အကဲဖြတ်အမှတ် အမြင့်ဆုံး မူဝါဒ။ လေ့ကျင့်မှုအဆုံးမှာ ဒီဟာကို ပြန်သိမ်းတယ်။
    Highest-scoring policy seen in evaluation. Training restores it at the end.
    """

    score: float
    network: dict[str, torch.Tensor]
    observation_mean: np.ndarray
    observation_variance: np.ndarray


def train(steps: int, save_path: Path, seed: int, resume: Path | None) -> None:
    """PPO လေ့ကျင့်မှုတစ်ခုလုံး။ ပြီးရင် မော်ဒယ်ကို သိမ်းတယ်။
    Run one PPO training session and save the checkpoint.
    """
    environment = CartPoleEnv(seed=seed)
    evaluation_environment = CartPoleEnv(seed=seed + 1)
    # torch.manual_seed(seed) fixes PyTorch's random number generator so the same --seed produces the same training run.
    torch.manual_seed(seed)
    device = torch.device("cpu")
    network = ActorCritic(environment.observation_size, environment.action_size).to(device)
    optimizer = torch.optim.Adam(network.parameters(), lr=LEARNING_RATE)

    observation_mean = np.zeros(environment.observation_size, dtype=np.float64)
    observation_variance = np.ones(environment.observation_size, dtype=np.float64)
    observation_count = INITIAL_OBSERVATION_COUNT
    # ဆက်လေ့ကျင့်ရင် သိမ်းထားတဲ့ ကွန်ရက်နဲ့ အခြေအနေစာရင်းကို ပြန်ယူတယ်။
    # Resume loads the saved network and its observation statistics.
    if resume is not None:
        saved_network, observation_mean, observation_variance = load_policy(resume)
        network.load_state_dict(saved_network.state_dict())
        observation_count = RESUME_OBSERVATION_COUNT
        network.train()

    rollout_size = ROLLOUT_SIZE
    discount = DISCOUNT
    gae_lambda = GAE_LAMBDA
    optimization_epochs = OPTIMIZATION_EPOCHS
    minibatch_size = MINIBATCH_SIZE
    clip_range = CLIP_RANGE
    # ကျပန်းအား ကြီးရင် တိုင် အပေါ်ရောက်တာနဲ့ ပြန်ပြုတ်တယ်။ ဒါကြောင့် ဒီဆုက သေးတယ်။
    # A large entropy bonus keeps the cart force noisy, and a noisy force
    # knocks the pole off the top as soon as it arrives.
    entropy_coefficient = ENTROPY_COEFFICIENT

    completed_steps = 0
    phase: str | None = None

    def begin_episode() -> np.ndarray:
        """အပိုင်းသစ် စပြီး အစအခြေအနေကို ပြန်ပေးတယ်။ အဆင့်ပြောင်းရင် ပုံနှိပ်တယ်။
        Start one episode and return its first observation. Print when the phase changes.
        """
        nonlocal phase
        next_phase = schedule_name(completed_steps)
        if next_phase != phase:
            phase = next_phase
            print(f"episodes start {phase}")
        pole_angle, cart_position, joint_velocity = sample_start(environment.random_generator, completed_steps)
        return environment.reset(
            pole_angle=pole_angle,
            cart_position=cart_position,
            joint_velocity=joint_velocity,
            explore=False,
        )

    observation = begin_episode()
    episode_return = 0.0
    episode_length = 0
    finished_returns: list[tuple[float, int]] = []
    update_index = 0
    best: _Best | None = None

    print(
        f"cart-pole PPO  observation {environment.observation_size}  force ±{environment.force:.0f} N  "
        f"control {CONTROL_TIMESTEP:.3f} s  steps {steps}"
    )

    while completed_steps < steps:
        rollout_length = min(rollout_size, steps - completed_steps)
        raw_observation_buffer = np.zeros((rollout_length, environment.observation_size), dtype=np.float64)
        normalized_observation_buffer = np.zeros((rollout_length, environment.observation_size), dtype=np.float32)
        action_buffer = np.zeros((rollout_length, environment.action_size), dtype=np.float32)
        log_probability_buffer = np.zeros(rollout_length, dtype=np.float32)
        reward_buffer = np.zeros(rollout_length, dtype=np.float32)
        value_buffer = np.zeros(rollout_length, dtype=np.float32)
        next_value_buffer = np.zeros(rollout_length, dtype=np.float32)
        termination_buffer = np.zeros(rollout_length, dtype=np.float32)
        height_buffer = np.zeros(rollout_length, dtype=np.float32)
        held_buffer = np.zeros(rollout_length, dtype=np.float32)

        # မူဝါဒနဲ့ ကစား၊ အခြေအနေ၊ လုပ်ဆောင်ချက်၊ ဆုကို မှတ်ထားတယ်။
        # Play the policy and record observations, actions, and rewards.
        for time_index in range(rollout_length):
            raw_observation_buffer[time_index] = observation
            normalized_observation = normalize(observation, observation_mean, observation_variance)
            observation_tensor = torch.as_tensor(normalized_observation, device=device).unsqueeze(0)
            with torch.no_grad():
                action_mean, value = network.forward(observation_tensor)
                action_distribution = network._dist(action_mean)
                sampled_action = action_distribution.sample()
                log_probability = action_distribution.log_prob(sampled_action).sum(-1)
            raw_action = sampled_action.squeeze(0).cpu().numpy()
            applied_action = np.clip(raw_action, -1.0, 1.0)
            next_observation, reward, terminated, truncated, info = environment.step(applied_action)
            with torch.no_grad():
                # ပြုတ်ကျလို့ ပြီးရင် နောက်တန်ဖိုး ၀။ အချိန်ကုန်ရုံဆို နောက်အခြေအနေတန်ဖိုးကို သုံးတယ်။
                # A fall ends the future, so the next value is 0. A timeout still uses the next state's value.
                if terminated:
                    next_value = 0.0
                else:
                    next_normalized_observation = normalize(next_observation, observation_mean, observation_variance)
                    next_observation_tensor = torch.as_tensor(next_normalized_observation, device=device).unsqueeze(0)
                    next_value = float(network.forward(next_observation_tensor)[1].item())

            normalized_observation_buffer[time_index] = normalized_observation
            action_buffer[time_index] = raw_action
            log_probability_buffer[time_index] = float(log_probability.item())
            reward_buffer[time_index] = reward
            value_buffer[time_index] = float(value.item())
            next_value_buffer[time_index] = next_value
            termination_buffer[time_index] = float(terminated)
            height_buffer[time_index] = info["upright"]
            held_buffer[time_index] = info["held"]

            episode_return += reward
            episode_length += 1
            if terminated or truncated:
                finished_returns.append((episode_return, episode_length))
                episode_return = 0.0
                episode_length = 0
                observation = begin_episode()
            else:
                observation = next_observation

        observation_mean, observation_variance, observation_count = _running_stats_update(
            observation_mean, observation_variance, observation_count, raw_observation_buffer
        )
        # နောက်ပြန်လျှောက်ပြီး အားသာချက်ကို တွက်တယ်။ ပြီးရင် ပျမ်းမျှ ၀ ဖြစ်အောင် ညှိတယ်။
        # Walk backward to compute advantages, then center them at mean 0.
        advantages = np.zeros(rollout_length, dtype=np.float32)
        last_advantage = 0.0
        for time_index in range(rollout_length - 1, -1, -1):
            temporal_difference = (
                reward_buffer[time_index]
                + discount * next_value_buffer[time_index]
                - value_buffer[time_index]
            )
            last_advantage = temporal_difference + discount * gae_lambda * (1.0 - termination_buffer[time_index]) * last_advantage
            advantages[time_index] = last_advantage
        returns = advantages + value_buffer
        advantages = (advantages - advantages.mean()) / (advantages.std() + ADVANTAGE_EPSILON)

        observation_batch = torch.as_tensor(normalized_observation_buffer, device=device)
        action_batch = torch.as_tensor(action_buffer, device=device)
        old_log_probability = torch.as_tensor(log_probability_buffer, device=device)
        advantage_batch = torch.as_tensor(advantages, device=device)
        return_batch = torch.as_tensor(returns, device=device)

        # မူဝါဒကို ဖြည်းဖြည်းပဲ ပြင်တယ်။ အဟောင်းနဲ့ အသစ် ဖြစ်နိုင်ခြေကွာလွန်းရင် ညှပ်တယ်။
        # Update the policy in small steps. Clip the update when the new action
        # probability moves too far from the one that collected the rollout.
        for _ in range(optimization_epochs):
            permutation = torch.randperm(rollout_length)
            for minibatch_start in range(0, rollout_length, minibatch_size):
                minibatch_index = permutation[minibatch_start : minibatch_start + minibatch_size]
                new_log_probability, entropy, value = network.evaluate(
                    observation_batch[minibatch_index],
                    action_batch[minibatch_index],
                )
                probability_ratio = (new_log_probability - old_log_probability[minibatch_index]).exp()
                unclipped = probability_ratio * advantage_batch[minibatch_index]
                clipped = probability_ratio.clamp(1.0 - clip_range, 1.0 + clip_range) * advantage_batch[minibatch_index]
                surrogate = torch.min(unclipped, clipped)
                value_loss = (value - return_batch[minibatch_index]).pow(2).mean()
                loss = -surrogate.mean() + VALUE_LOSS_COEFFICIENT * value_loss - entropy_coefficient * entropy.mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(network.parameters(), GRADIENT_CLIP)
                optimizer.step()

        completed_steps += rollout_length
        update_index += 1
        if finished_returns:
            recent_episodes = finished_returns[-RECENT_EPISODE_COUNT:]
            mean_return = sum(episode[0] for episode in recent_episodes) / len(recent_episodes)
            mean_length = sum(episode[1] for episode in recent_episodes) / len(recent_episodes)
        else:
            mean_return = episode_return
            mean_length = float(episode_length)
        action_standard_deviation = float(
            network.log_standard_deviation.clamp(
                LOG_STANDARD_DEVIATION_MINIMUM,
                LOG_STANDARD_DEVIATION_MAXIMUM,
            ).exp().mean().item()
        )
        print(
            f"update {update_index:4d}  steps {completed_steps:7d}  "
            f"return {mean_return:7.2f}  length {mean_length:6.1f}  "
            f"height {height_buffer.mean():.2f}  hold {held_buffer.mean():.2f}  "
            f"std {action_standard_deviation:.2f}"
        )

        if update_index % SAVE_INTERVAL == 0:
            save_checkpoint(
                save_path,
                network,
                observation_mean,
                observation_variance,
                environment.observation_size,
                environment.action_size,
            )
            print(f"saved {save_path}")
            # အောက်က စတာနဲ့ ယိမ်းနေတာ နှစ်ခုလုံး စမ်းတယ်။ ယိမ်းကိုင်တာ ပျောက်ရင် အမှတ်မတက်ဘူး။
            # Test both a hanging start and a lean. A lucky swing cannot replace a policy that can balance.
            hanging_angles, _, hanging_ended = rollout_policy(
                evaluation_environment,
                network,
                observation_mean,
                observation_variance,
                np.pi,
                EVALUATION_HANG_SECONDS,
            )
            lean_angles, _, _ = rollout_policy(
                evaluation_environment,
                network,
                observation_mean,
                observation_variance,
                EVALUATION_LEAN_ANGLE,
                EVALUATION_LEAN_SECONDS,
            )
            score = upright_fraction(hanging_angles, EVALUATION_TAIL_SECONDS)
            lean_score = upright_fraction(lean_angles, EVALUATION_TAIL_SECONDS)
            final_angle = np.rad2deg(hanging_angles[-1]) if hanging_angles.size else float("nan")
            rank = LEAN_SCORE_WEIGHT * lean_score + HANG_SCORE_WEIGHT * score
            print(
                f"eval    update {update_index:4d}  "
                f"hold from lean {lean_score:.2f}  "
                f"from down, last 4s upright {score:.2f}  final {final_angle:+.1f} deg  ended {hanging_ended}"
            )
            if best is None or rank > best["score"]:
                best = {
                    "score": rank,
                    "network": copy.deepcopy(network.state_dict()),
                    "observation_mean": observation_mean.copy(),
                    "observation_variance": observation_variance.copy(),
                }
        if update_index % PREVIEW_INTERVAL == 0:
            preview_policy(network, observation_mean, observation_variance, update_index)

    # နောက်ဆုံးကွန်ရက်က အကောင်းဆုံးအကဲဖြတ်ထက် ညံ့ရင် အကောင်းဆုံးကို ပြန်ထားတယ်။
    # If the last network scores below the best evaluation, restore that best one.
    if best is not None:
        hanging_angles, _, _ = rollout_policy(
            evaluation_environment,
            network,
            observation_mean,
            observation_variance,
            np.pi,
            EVALUATION_HANG_SECONDS,
        )
        lean_angles, _, _ = rollout_policy(
            evaluation_environment,
            network,
            observation_mean,
            observation_variance,
            EVALUATION_LEAN_ANGLE,
            EVALUATION_LEAN_SECONDS,
        )
        final_score = (
            LEAN_SCORE_WEIGHT * upright_fraction(lean_angles, EVALUATION_TAIL_SECONDS)
            + HANG_SCORE_WEIGHT * upright_fraction(hanging_angles, EVALUATION_TAIL_SECONDS)
        )
        if best["score"] > final_score:
            network.load_state_dict(best["network"])
            observation_mean = best["observation_mean"]
            observation_variance = best["observation_variance"]
            print(f"kept best eval {best['score']:.2f} over final {final_score:.2f}")
    save_checkpoint(
        save_path,
        network,
        observation_mean,
        observation_variance,
        environment.observation_size,
        environment.action_size,
    )
    print(f"saved {save_path}")


def main() -> None:
    """လေ့ကျင့်၊ ဆက်လေ့ကျင့်၊ ပြန်ကြည့်၊ ဒါမှမဟုတ် ပြတင်းမပါ စစ်တယ်။
    Train, resume, watch in the viewer, or check with no window.
    """
    parser = argparse.ArgumentParser(description="Train or play a cart-pole PPO policy")
    parser.add_argument("--steps", type=int, default=TRAINING_STEPS, help="control steps to train")
    parser.add_argument("--save", type=Path, default=CHECKPOINT_PATH)
    parser.add_argument("--play", type=Path, default=None, help="checkpoint to run in the viewer")
    parser.add_argument("--watch", action="store_true", help="run the saved policy in the viewer")
    parser.add_argument("--check", action="store_true", help="run the saved policy with no window")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", type=Path, default=None, help="checkpoint to keep training")
    arguments = parser.parse_args()
    if arguments.watch or arguments.play is not None:
        play(arguments.save if arguments.play is None else arguments.play)
    elif arguments.check:
        network, observation_mean, observation_variance = load_policy(arguments.save)
        passed = check_policy(network, observation_mean, observation_variance)
        raise SystemExit(0 if passed else 1)
    else:
        train(arguments.steps, arguments.save, arguments.seed, arguments.resume)


if __name__ == "__main__":
    main()
