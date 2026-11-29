from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from action import observation_tensor, to_numpy_action
from checkpoint import save_checkpoint
from config import (
    BALANCE_ANGLE_SPREAD,
    BALANCE_TIMESTEPS,
    CHECKPOINT_PATH,
    CLIP_EPSILON,
    CONTROL_TIMESTEP,
    DOWNWARD_ANGLE_NOISE,
    EVALUATION_INTERVAL,
    EVALUATION_UPRIGHT_ANGLE,
    ENTROPY_COEFFICIENT,
    GAE_LAMBDA,
    GAMMA,
    LEARNING_RATE,
    MAX_GRAD_NORM,
    MINIBATCH_SIZE,
    ROLLOUT_STEPS,
    SEED,
    TOTAL_TIMESTEPS,
    TRAINING_PLOT_PATH,
    UPDATE_EPOCHS,
    VALUE_COEFFICIENT,
    WIDEN_TIMESTEPS,
)
from device import training_device as choose_training_device
from env import CartPoleEnv, wrap
from network import ActorCritic
from training_plot import save_training_plot


def calculate_gae(
    reward_batch: torch.Tensor,
    termination_batch: torch.Tensor,
    value_batch: torch.Tensor,
    next_value_batch: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    advantage_batch = torch.zeros_like(reward_batch)
    credit_from_later_steps = 0.0

    for time_index in reversed(range(len(reward_batch))):
        # A fall cuts future credit. next_value_batch is already 0 after a fall,
        # or the critic value of the next state after a timeout or continue.
        next_state_still_counts = 1.0 - termination_batch[time_index]
        better_than_expected = (
            reward_batch[time_index]
            + GAMMA * next_value_batch[time_index] * next_state_still_counts
            - value_batch[time_index]
        )
        credit_from_later_steps = (
            better_than_expected
            + GAMMA * GAE_LAMBDA * next_state_still_counts * credit_from_later_steps
        )
        advantage_batch[time_index] = credit_from_later_steps

    return_batch = advantage_batch + value_batch
    return advantage_batch, return_batch


def ppo_update(
    network: ActorCritic,
    optimizer: optim.Optimizer,
    observation_batch: torch.Tensor,
    raw_action_batch: torch.Tensor,
    old_log_probability_batch: torch.Tensor,
    advantage_batch: torch.Tensor,
    return_batch: torch.Tensor,
) -> None:
    total_sample_count = len(observation_batch)

    for _ in range(UPDATE_EPOCHS):
        shuffled_sample_order = torch.randperm(total_sample_count, device=observation_batch.device)

        for minibatch_start in range(0, total_sample_count, MINIBATCH_SIZE):
            minibatch_indices = shuffled_sample_order[minibatch_start : minibatch_start + MINIBATCH_SIZE]

            minibatch_observations = observation_batch[minibatch_indices]
            minibatch_raw_actions = raw_action_batch[minibatch_indices]
            minibatch_old_log_probabilities = old_log_probability_batch[minibatch_indices]
            minibatch_advantages = advantage_batch[minibatch_indices]
            minibatch_returns = return_batch[minibatch_indices]

            _, _, new_log_probabilities, entropy, new_values = network.get_action_and_value(
                minibatch_observations,
                minibatch_raw_actions,
            )

            probability_ratio = torch.exp(new_log_probabilities - minibatch_old_log_probabilities)
            minibatch_advantages = (minibatch_advantages - minibatch_advantages.mean()) / (
                minibatch_advantages.std(unbiased=False) + 1e-8
            )

            unclipped_policy_objective = probability_ratio * minibatch_advantages
            clipped_policy_objective = (
                torch.clamp(probability_ratio, 1.0 - CLIP_EPSILON, 1.0 + CLIP_EPSILON)
                * minibatch_advantages
            )
            actor_loss = -torch.minimum(unclipped_policy_objective, clipped_policy_objective).mean()

            critic_loss = VALUE_COEFFICIENT * (minibatch_returns - new_values).pow(2).mean()
            entropy_bonus = entropy.mean()

            total_loss = actor_loss + critic_loss - ENTROPY_COEFFICIENT * entropy_bonus

            optimizer.zero_grad()
            total_loss.backward()
            nn.utils.clip_grad_norm_(network.parameters(), MAX_GRAD_NORM)
            optimizer.step()


def train(
    total_timesteps: int = TOTAL_TIMESTEPS,
    seed: int = SEED,
    checkpoint_path=CHECKPOINT_PATH,
    initial_network: ActorCritic | None = None,
) -> ActorCritic:
    torch.manual_seed(seed)
    np.random.seed(seed)

    selected_device = choose_training_device()
    environment = CartPoleEnv()
    evaluation_environment = CartPoleEnv()
    network: ActorCritic = (
        initial_network.to(selected_device)
        if initial_network is not None
        else ActorCritic().to(selected_device)
    )
    network.train()  # switch to training mode
    optimizer: optim.Optimizer = optim.Adam(network.parameters(), lr=LEARNING_RATE)

    completed_control_steps = 0
    current_episode_reward = 0.0
    finished_episode_steps: list[int] = []
    finished_episode_rewards: list[float] = []
    evaluation_steps: list[int] = []
    evaluation_scores: list[float] = []
    best_evaluation_score = float("-inf")
    best_network_weights = copy.deepcopy(network.state_dict())
    completed_ppo_updates = 0
    training_plot_disabled = False

    def sample_start_angle(completed_steps: int) -> float:
        if completed_steps < BALANCE_TIMESTEPS:
            return float(np.random.uniform(-BALANCE_ANGLE_SPREAD, BALANCE_ANGLE_SPREAD))
        if completed_steps < BALANCE_TIMESTEPS + WIDEN_TIMESTEPS:
            widening_progress = (completed_steps - BALANCE_TIMESTEPS) / WIDEN_TIMESTEPS
            angle_spread = BALANCE_ANGLE_SPREAD + widening_progress * (np.pi - BALANCE_ANGLE_SPREAD)
            return float(np.random.uniform(-angle_spread, angle_spread))
        return float(np.pi + np.random.uniform(-DOWNWARD_ANGLE_NOISE, DOWNWARD_ANGLE_NOISE))

    def evaluate_from_downward(evaluation_episode_count: int = 3) -> float:
        was_in_training_mode = network.training
        network.eval()
        evaluation_scores: list[float] = []
        try:
            for _ in range(evaluation_episode_count):
                evaluation_environment.reset(pole_angle=np.pi)
                observation = evaluation_environment.get_observation()
                upright_history: list[float] = []
                for _ in range(evaluation_environment.max_episode_steps):
                    observation_as_tensor = observation_tensor(observation, selected_device)
                    with torch.no_grad():
                        action, _ = network.act_deterministic(observation_as_tensor)
                    observation, _, terminated, truncated, _ = evaluation_environment.step(
                        to_numpy_action(action)
                    )
                    pole_angle = wrap(float(evaluation_environment.data.qpos[1]))
                    upright_history.append(float(abs(pole_angle) < EVALUATION_UPRIGHT_ANGLE))
                    if terminated or truncated:
                        break
                final_window = upright_history[-200:]
                evaluation_scores.append(float(np.mean(final_window)) if final_window else 0.0)
        finally:
            network.train(was_in_training_mode)
        return float(np.mean(evaluation_scores))

    def maybe_update_best(evaluation_score: float) -> None:
        nonlocal best_evaluation_score, best_network_weights
        if evaluation_score > best_evaluation_score:
            best_evaluation_score = evaluation_score
            best_network_weights = copy.deepcopy(network.state_dict())
            save_checkpoint(checkpoint_path, network)
            print(
                f"best_policy_updated total_steps={completed_control_steps} "
                f"evaluation_score={best_evaluation_score:.3f} path={checkpoint_path}"
            )

    def maybe_save_training_plot() -> None:
        nonlocal training_plot_disabled
        if training_plot_disabled:
            return
        try:
            save_training_plot(
                finished_episode_steps,
                finished_episode_rewards,
                evaluation_steps,
                evaluation_scores,
            )
        except ImportError as error:
            training_plot_disabled = True
            print(f"training_plot_skipped install_matplotlib={error}")
        except Exception as error:
            training_plot_disabled = True
            print(f"training_plot_disabled error={error}")

    environment.reset(pole_angle=sample_start_angle(completed_control_steps))
    observation: np.ndarray = environment.get_observation()
    print(
        f"cart-pole PPO force±{environment.force_limit:.0f}N "
        f"control={CONTROL_TIMESTEP:.3f}s "
        f"steps={total_timesteps} device={selected_device} plot={TRAINING_PLOT_PATH}"
    )

    while completed_control_steps < total_timesteps:
        observation_buffer: list[np.ndarray] = []
        raw_action_buffer: list[np.ndarray] = []
        log_probability_buffer: list[float] = []
        reward_buffer: list[float] = []
        termination_buffer: list[float] = []
        value_buffer: list[float] = []
        next_value_buffer: list[float] = []

        for _ in range(ROLLOUT_STEPS):
            observation_as_tensor = observation_tensor(observation, selected_device)

            with torch.no_grad():
                action, raw_action, log_probability, _, value_estimate = network.get_action_and_value(
                    observation_as_tensor
                )

            next_observation, reward, terminated, truncated, _ = environment.step(
                to_numpy_action(action)
            )
            episode_finished = terminated or truncated

            if terminated:
                bootstrap_value = 0.0
            else:
                next_observation_as_tensor = observation_tensor(next_observation, selected_device)
                with torch.no_grad():
                    _, next_value_estimate = network(next_observation_as_tensor)
                bootstrap_value = float(next_value_estimate.item())

            observation_buffer.append(observation)
            raw_action_buffer.append(raw_action.cpu().numpy()[0])
            log_probability_buffer.append(float(log_probability.item()))
            reward_buffer.append(reward)
            termination_buffer.append(float(terminated))
            value_buffer.append(float(value_estimate.item()))
            next_value_buffer.append(bootstrap_value)

            observation = next_observation
            current_episode_reward += reward
            completed_control_steps += 1

            if episode_finished:
                finished_episode_steps.append(completed_control_steps)
                finished_episode_rewards.append(current_episode_reward)
                average_recent_reward = float(np.mean(finished_episode_rewards[-20:]))
                print(
                    f"step={completed_control_steps} "
                    f"episode_reward={current_episode_reward:.2f} "
                    f"average_reward={average_recent_reward:.2f}"
                )
                current_episode_reward = 0.0
                environment.reset(pole_angle=sample_start_angle(completed_control_steps))
                observation = environment.get_observation()

            if completed_control_steps >= total_timesteps:
                break

        observation_batch = torch.as_tensor(
            np.array(observation_buffer),
            dtype=torch.float32,
            device=selected_device,
        )
        raw_action_batch = torch.as_tensor(
            np.array(raw_action_buffer),
            dtype=torch.float32,
            device=selected_device,
        )
        old_log_probability_batch = torch.as_tensor(
            log_probability_buffer,
            dtype=torch.float32,
            device=selected_device,
        )
        reward_batch = torch.as_tensor(
            reward_buffer,
            dtype=torch.float32,
            device=selected_device,
        )
        termination_batch = torch.as_tensor(
            termination_buffer,
            dtype=torch.float32,
            device=selected_device,
        )
        value_batch = torch.as_tensor(
            value_buffer,
            dtype=torch.float32,
            device=selected_device,
        )
        next_value_batch = torch.as_tensor(
            next_value_buffer,
            dtype=torch.float32,
            device=selected_device,
        )

        advantage_batch, return_batch = calculate_gae(
            reward_batch,
            termination_batch,
            value_batch,
            next_value_batch,
        )

        ppo_update(
            network,
            optimizer,
            observation_batch,
            raw_action_batch,
            old_log_probability_batch,
            advantage_batch,
            return_batch,
        )
        completed_ppo_updates += 1

        print(f"ppo_update_completed total_steps={completed_control_steps}")

        if completed_ppo_updates % EVALUATION_INTERVAL == 0 or completed_control_steps >= total_timesteps:
            evaluation_score = evaluate_from_downward()
            print(
                f"evaluation_from_downward total_steps={completed_control_steps} "
                f"score={evaluation_score:.3f}"
            )
            evaluation_steps.append(completed_control_steps)
            evaluation_scores.append(evaluation_score)
            maybe_update_best(evaluation_score)
        maybe_save_training_plot()

    network.load_state_dict(best_network_weights)
    save_checkpoint(checkpoint_path, network)
    print(f"best_policy_restored evaluation_score={best_evaluation_score:.3f}")
    print(f"checkpoint_saved total_steps={completed_control_steps} path={checkpoint_path}")
    environment.close()
    evaluation_environment.close()
    return network
