from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from action import observation_tensor, to_numpy_action
from checkpoint import save_checkpoint
from config import (
    CHECKPOINT_PATH,
    CHECKPOINT_INTERVAL,
    CLIP_EPSILON,
    ENTROPY_COEFFICIENT,
    GAE_LAMBDA,
    GAMMA,
    LEARNING_RATE,
    MAX_GRAD_NORM,
    MINIBATCH_SIZE,
    ROLLOUT_STEPS,
    SEED,
    TOTAL_TIMESTEPS,
    UPDATE_EPOCHS,
    VALUE_COEFFICIENT,
)
from env import CartPoleEnv
from network import ActorCritic


def calculate_gae(
    rewards: torch.Tensor,
    dones: torch.Tensor,
    values: torch.Tensor,
    next_value: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    advantages = torch.zeros_like(rewards)
    last_gae = 0.0

    for t in reversed(range(len(rewards))):
        if t == len(rewards) - 1:
            next_non_terminal = 1.0 - dones[t]
            next_value_t = next_value
        else:
            next_non_terminal = 1.0 - dones[t]
            next_value_t = values[t + 1]

        delta = rewards[t] + GAMMA * next_value_t * next_non_terminal - values[t]
        last_gae = delta + GAMMA * GAE_LAMBDA * next_non_terminal * last_gae
        advantages[t] = last_gae

    returns = advantages + values
    return advantages, returns


def ppo_update(
    network: ActorCritic,
    optimizer: optim.Optimizer,
    states: torch.Tensor,
    raw_actions: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    returns: torch.Tensor,
) -> None:
    total_samples = len(states)

    for _ in range(UPDATE_EPOCHS):
        indices = torch.randperm(total_samples, device=states.device)

        for start in range(0, total_samples, MINIBATCH_SIZE):
            batch_indices = indices[start : start + MINIBATCH_SIZE]

            batch_states = states[batch_indices]
            batch_actions = raw_actions[batch_indices]
            batch_old_log_probs = old_log_probs[batch_indices]
            batch_advantages = advantages[batch_indices]
            batch_returns = returns[batch_indices]

            _, _, new_log_probs, entropy, new_values = network.get_action_and_value(
                batch_states,
                batch_actions,
            )

            ratio = torch.exp(new_log_probs - batch_old_log_probs)
            batch_advantages = (batch_advantages - batch_advantages.mean()) / (
                batch_advantages.std(unbiased=False) + 1e-8
            )

            policy_loss_1 = ratio * batch_advantages
            policy_loss_2 = torch.clamp(ratio, 1.0 - CLIP_EPSILON, 1.0 + CLIP_EPSILON) * batch_advantages
            actor_loss = -torch.minimum(policy_loss_1, policy_loss_2).mean()

            critic_loss = VALUE_COEFFICIENT * (batch_returns - new_values).pow(2).mean()
            entropy_bonus = entropy.mean()

            loss = actor_loss + critic_loss - ENTROPY_COEFFICIENT * entropy_bonus

            optimizer.zero_grad()
            loss.backward()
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

    device = torch.device("cpu")
    env = CartPoleEnv()
    network = initial_network.to(device) if initial_network is not None else ActorCritic().to(device)
    network.train()
    optimizer = optim.Adam(network.parameters(), lr=LEARNING_RATE)

    obs = env.reset()
    global_step = 0
    episode_reward = 0.0
    episode_rewards: list[float] = []
    best_average_reward = float("-inf")
    best_state_dict = copy.deepcopy(network.state_dict())

    while global_step < total_timesteps:
        states: list[np.ndarray] = []
        raw_actions: list[np.ndarray] = []
        log_probs: list[float] = []
        rewards: list[float] = []
        dones: list[float] = []
        values: list[float] = []

        for _ in range(ROLLOUT_STEPS):
            state_tensor = observation_tensor(obs, device)

            with torch.no_grad():
                action, raw_action, log_prob, _, value = network.get_action_and_value(state_tensor)

            next_obs, reward, terminated, truncated, _ = env.step(to_numpy_action(action))
            done = terminated or truncated

            states.append(obs)
            raw_actions.append(raw_action.cpu().numpy()[0])
            log_probs.append(float(log_prob.item()))
            rewards.append(reward)
            dones.append(float(done))
            values.append(float(value.item()))

            obs = next_obs
            episode_reward += reward
            global_step += 1

            if global_step % CHECKPOINT_INTERVAL == 0:
                save_checkpoint(checkpoint_path, network)
                print(f"checkpoint_saved total_steps={global_step} path={checkpoint_path}")

            if done:
                episode_rewards.append(episode_reward)
                average_reward = float(np.mean(episode_rewards[-20:]))
                print(
                    f"step={global_step} "
                    f"episode_reward={episode_reward:.2f} "
                    f"average_reward={average_reward:.2f}"
                )
                if average_reward > best_average_reward:
                    best_average_reward = average_reward
                    best_state_dict = copy.deepcopy(network.state_dict())
                    print(
                        f"best_policy_updated total_steps={global_step} "
                        f"average_reward={best_average_reward:.2f}"
                    )
                episode_reward = 0.0
                obs = env.reset()

            if global_step >= total_timesteps:
                break

        state_tensor = observation_tensor(obs, device)
        with torch.no_grad():
            _, next_value = network(state_tensor)

        state_batch = torch.as_tensor(np.array(states), dtype=torch.float32, device=device)
        raw_action_batch = torch.as_tensor(np.array(raw_actions), dtype=torch.float32, device=device)
        old_log_prob_batch = torch.as_tensor(log_probs, dtype=torch.float32, device=device)
        reward_batch = torch.as_tensor(rewards, dtype=torch.float32, device=device)
        done_batch = torch.as_tensor(dones, dtype=torch.float32, device=device)
        value_batch = torch.as_tensor(values, dtype=torch.float32, device=device)

        advantages, returns = calculate_gae(
            reward_batch,
            done_batch,
            value_batch,
            float(next_value.item()),
        )

        ppo_update(
            network,
            optimizer,
            state_batch,
            raw_action_batch,
            old_log_prob_batch,
            advantages,
            returns,
        )

        print(f"ppo_update_completed total_steps={global_step}")

    network.load_state_dict(best_state_dict)
    save_checkpoint(checkpoint_path, network)
    print(f"best_policy_restored average_reward={best_average_reward:.2f}")
    print(f"checkpoint_saved total_steps={global_step} path={checkpoint_path}")
    env.close()
    return network
