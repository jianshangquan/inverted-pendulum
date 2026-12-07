from __future__ import annotations

import time

import numpy as np
import torch

from action import to_numpy_action
from config import CONTROL_TIMESTEP, MAX_EPISODE_STEPS, PLAY_RESET_SECONDS
from env import CartPoleEnv
from network import ActorCriticNetwork


class Play:
    # Uses a trained network without learning.
    # - check(): run a few quiet episodes and print scores
    # - run(): open the MuJoCo viewer and watch the policy

    def __init__(self, network: ActorCriticNetwork, device: torch.device) -> None:
        self.network = network
        self.device = device

    def rollout(self, episode_count: int = 1) -> tuple[float, float]:
        environment = CartPoleEnv()
        episode_rewards: list[float] = []
        episode_lengths: list[int] = []

        for _ in range(episode_count):
            environment.reset()
            observation = environment.get_observation()

            current_episode_reward = 0.0
            current_episode_length = 0

            for _ in range(MAX_EPISODE_STEPS):
                observation_as_tensor = observation.to_tensor(self.device)

                # Deterministic action = no exploration noise
                with torch.no_grad():
                    action, _ = self.network.act_deterministic(observation_as_tensor)

                force_command = environment.apply_action(to_numpy_action(action))
                observation = environment.get_observation()
                reward, _ = environment.calculate_score_of_given_observation(
                    observation, force_command
                )
                terminated = environment.is_terminated(observation)
                truncated = environment.is_truncated()

                current_episode_reward += reward
                current_episode_length += 1

                if terminated or truncated:
                    break

            episode_rewards.append(current_episode_reward)
            episode_lengths.append(current_episode_length)

        environment.close()
        average_reward = float(np.mean(episode_rewards))
        average_length = float(np.mean(episode_lengths))
        return average_reward, average_length

    def check(self, episode_count: int = 5) -> bool:
        average_reward, average_length = self.rollout(episode_count=episode_count)
        print(
            f"check average_reward={average_reward:.2f} "
            f"average_length={average_length:.1f}"
        )
        return True

    def run(self) -> None:
        import mujoco.viewer

        environment = CartPoleEnv()

        # In the viewer, allow a long episode before auto-reset
        environment.max_episode_steps = max(
            1, int(round(PLAY_RESET_SECONDS / CONTROL_TIMESTEP))
        )

        # Always start hanging down so we can see swing-up
        environment.reset(pole_angle=np.pi)
        observation = environment.get_observation()

        print(
            "MuJoCo viewer started. "
            f"Episode timeout is about {PLAY_RESET_SECONDS / 60.0:.1f} minutes."
        )

        with mujoco.viewer.launch_passive(
            environment.model, environment.data
        ) as viewer:
            while viewer.is_running():
                step_started_at = time.time()

                observation_as_tensor = observation.to_tensor(self.device)
                with torch.no_grad():
                    action, _ = self.network.act_deterministic(observation_as_tensor)

                force_command = environment.apply_action(to_numpy_action(action))
                observation = environment.get_observation()
                environment.calculate_score_of_given_observation(
                    observation, force_command
                )
                truncated = environment.is_truncated()

                viewer.sync()

                if truncated:
                    environment.reset(pole_angle=np.pi)
                    observation = environment.get_observation()
                    viewer.sync()

                # Keep viewer timing close to real control speed
                elapsed = time.time() - step_started_at
                remaining_sleep_time = CONTROL_TIMESTEP - elapsed
                if remaining_sleep_time > 0:
                    time.sleep(remaining_sleep_time)

        environment.close()
