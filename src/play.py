from __future__ import annotations

import time

import numpy as np
import torch

from action import observation_tensor, to_numpy_action
from config import CONTROL_TIMESTEP, MAX_EPISODE_STEPS, PLAY_RESET_SECONDS
from env import CartPoleEnv
from network import ActorCritic


def rollout_policy(
    network: ActorCritic,
    device: torch.device,
    episodes: int = 1,
) -> tuple[float, float]:
    env = CartPoleEnv()
    rewards: list[float] = []
    lengths: list[int] = []

    for _ in range(episodes):
        obs = env.reset()
        episode_reward = 0.0
        episode_length = 0

        for _ in range(MAX_EPISODE_STEPS):
            state = observation_tensor(obs, device)
            with torch.no_grad():
                action, _ = network.act_deterministic(state)
            obs, reward, terminated, truncated, _ = env.step(to_numpy_action(action))
            episode_reward += reward
            episode_length += 1
            if terminated or truncated:
                break

        rewards.append(episode_reward)
        lengths.append(episode_length)

    env.close()
    return float(np.mean(rewards)), float(np.mean(lengths))


def check_policy(network: ActorCritic, device: torch.device, episodes: int = 5) -> bool:
    average_reward, average_length = rollout_policy(network, device, episodes=episodes)
    print(f"check average_reward={average_reward:.2f} average_length={average_length:.1f}")
    return True


def play_policy(network: ActorCritic, device: torch.device) -> None:
    import mujoco.viewer

    env = CartPoleEnv()
    env.max_episode_steps = max(1, int(round(PLAY_RESET_SECONDS / CONTROL_TIMESTEP)))
    obs = env.reset(pole_angle=np.pi)

    print(f"MuJoCo viewer started. Episode timeout is about {PLAY_RESET_SECONDS / 60.0:.1f} minutes.")
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        while viewer.is_running():
            started = time.time()
            state = observation_tensor(obs, device)
            with torch.no_grad():
                action, _ = network.act_deterministic(state)
            obs, _, _, truncated, _ = env.step(to_numpy_action(action))
            viewer.sync()

            # Only restart on the long play timeout, not when the pole falls.
            if truncated:
                obs = env.reset(pole_angle=np.pi)
                viewer.sync()

            remaining = CONTROL_TIMESTEP - (time.time() - started)
            if remaining > 0:
                time.sleep(remaining)

    env.close()
