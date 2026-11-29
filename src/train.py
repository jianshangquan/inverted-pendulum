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
    UPDATE_EPOCHS,
    VALUE_COEFFICIENT,
    WIDEN_TIMESTEPS,
)
from env import CartPoleEnv, wrap
from network import ActorCritic


def calculate_gae(
    rewards: torch.Tensor,
    terminations: torch.Tensor,
    values: torch.Tensor,
    next_values: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    advantages = torch.zeros_like(rewards)
    last_gae = 0.0

    for t in reversed(range(len(rewards))):
        # terminations cut credit across falls.
        # next_values already use 0 after a fall, or V(s') after a timeout/continue.
        next_non_terminal = 1.0 - terminations[t]
        delta = rewards[t] + GAMMA * next_values[t] * next_non_terminal - values[t]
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
    evaluation_env = CartPoleEnv()
    network = initial_network.to(device) if initial_network is not None else ActorCritic().to(device)
    network.train()
    optimizer = optim.Adam(network.parameters(), lr=LEARNING_RATE)

    global_step = 0
    episode_reward = 0.0
    episode_rewards: list[float] = []
    best_evaluation_score = float("-inf")
    best_state_dict = copy.deepcopy(network.state_dict())
    update_index = 0

    def sample_start_angle(step: int) -> float:
        if step < BALANCE_TIMESTEPS:
            return float(np.random.uniform(-BALANCE_ANGLE_SPREAD, BALANCE_ANGLE_SPREAD))
        if step < BALANCE_TIMESTEPS + WIDEN_TIMESTEPS:
            blend = (step - BALANCE_TIMESTEPS) / WIDEN_TIMESTEPS
            spread = BALANCE_ANGLE_SPREAD + blend * (np.pi - BALANCE_ANGLE_SPREAD)
            return float(np.random.uniform(-spread, spread))
        return float(np.pi + np.random.uniform(-DOWNWARD_ANGLE_NOISE, DOWNWARD_ANGLE_NOISE))

    def evaluate_from_downward(episodes: int = 3) -> float:
        was_training = network.training
        network.eval()
        scores: list[float] = []
        try:
            for _ in range(episodes):
                observation = evaluation_env.reset(pole_angle=np.pi)
                upright_history: list[float] = []
                for _ in range(evaluation_env.max_episode_steps):
                    state_tensor = observation_tensor(observation, device)
                    with torch.no_grad():
                        action, _ = network.act_deterministic(state_tensor)
                    observation, _, terminated, truncated, _ = evaluation_env.step(to_numpy_action(action))
                    pole_angle = wrap(float(evaluation_env.data.qpos[1]))
                    upright_history.append(float(abs(pole_angle) < EVALUATION_UPRIGHT_ANGLE))
                    if terminated or truncated:
                        break
                tail = upright_history[-200:]
                scores.append(float(np.mean(tail)) if tail else 0.0)
        finally:
            network.train(was_training)
        return float(np.mean(scores))

    def maybe_update_best(score: float) -> None:
        nonlocal best_evaluation_score, best_state_dict
        if score > best_evaluation_score:
            best_evaluation_score = score
            best_state_dict = copy.deepcopy(network.state_dict())
            save_checkpoint(checkpoint_path, network)
            print(
                f"best_policy_updated total_steps={global_step} "
                f"evaluation_score={best_evaluation_score:.3f} path={checkpoint_path}"
            )

    obs = env.reset(pole_angle=sample_start_angle(global_step))
    print(
        f"cart-pole PPO force±{env.force_limit:.0f}N "
        f"control={CONTROL_TIMESTEP:.3f}s "
        f"steps={total_timesteps} device={device}"
    )

    while global_step < total_timesteps:
        states: list[np.ndarray] = []
        raw_actions: list[np.ndarray] = []
        log_probs: list[float] = []
        rewards: list[float] = []
        terminations: list[float] = []
        values: list[float] = []
        next_values: list[float] = []

        for _ in range(ROLLOUT_STEPS):
            state_tensor = observation_tensor(obs, device)

            with torch.no_grad():
                action, raw_action, log_prob, _, value = network.get_action_and_value(state_tensor)

            next_obs, reward, terminated, truncated, _ = env.step(to_numpy_action(action))
            done = terminated or truncated

            if terminated:
                bootstrap_value = 0.0
            else:
                next_state_tensor = observation_tensor(next_obs, device)
                with torch.no_grad():
                    _, next_value_tensor = network(next_state_tensor)
                bootstrap_value = float(next_value_tensor.item())

            states.append(obs)
            raw_actions.append(raw_action.cpu().numpy()[0])
            log_probs.append(float(log_prob.item()))
            rewards.append(reward)
            terminations.append(float(terminated))
            values.append(float(value.item()))
            next_values.append(bootstrap_value)

            obs = next_obs
            episode_reward += reward
            global_step += 1

            if done:
                episode_rewards.append(episode_reward)
                average_reward = float(np.mean(episode_rewards[-20:]))
                print(
                    f"step={global_step} "
                    f"episode_reward={episode_reward:.2f} "
                    f"average_reward={average_reward:.2f}"
                )
                episode_reward = 0.0
                obs = env.reset(pole_angle=sample_start_angle(global_step))

            if global_step >= total_timesteps:
                break

        state_batch = torch.as_tensor(np.array(states), dtype=torch.float32, device=device)
        raw_action_batch = torch.as_tensor(np.array(raw_actions), dtype=torch.float32, device=device)
        old_log_prob_batch = torch.as_tensor(log_probs, dtype=torch.float32, device=device)
        reward_batch = torch.as_tensor(rewards, dtype=torch.float32, device=device)
        termination_batch = torch.as_tensor(terminations, dtype=torch.float32, device=device)
        value_batch = torch.as_tensor(values, dtype=torch.float32, device=device)
        next_value_batch = torch.as_tensor(next_values, dtype=torch.float32, device=device)

        advantages, returns = calculate_gae(
            reward_batch,
            termination_batch,
            value_batch,
            next_value_batch,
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
        update_index += 1

        print(f"ppo_update_completed total_steps={global_step}")

        if update_index % EVALUATION_INTERVAL == 0 or global_step >= total_timesteps:
            evaluation_score = evaluate_from_downward()
            print(f"evaluation_from_downward total_steps={global_step} score={evaluation_score:.3f}")
            maybe_update_best(evaluation_score)


    network.load_state_dict(best_state_dict)
    save_checkpoint(checkpoint_path, network)
    print(f"best_policy_restored evaluation_score={best_evaluation_score:.3f}")
    print(f"checkpoint_saved total_steps={global_step} path={checkpoint_path}")
    env.close()
    evaluation_env.close()
    return network
