from __future__ import annotations

import copy

import numpy as np
import torch


class Tracking:
    """Training progress counters used for logging and best-policy restore.

    These values are for reporting / checkpoint selection, not PPO math.
    """

    def __init__(self, initial_network_weights: dict[str, torch.Tensor]) -> None:
        self._completed_control_steps = 0
        self._current_episode_reward = 0.0
        self._finished_episode_rewards: list[float] = []
        self._best_evaluation_score: float = float("-inf")
        self._best_network_weights: dict[str, torch.Tensor] = copy.deepcopy(
            initial_network_weights
        )
        self._completed_ppo_updates = 0

    def get_completed_control_steps(self) -> int:
        return self._completed_control_steps

    def set_completed_control_steps(self, completed_control_steps: int) -> None:
        self._completed_control_steps = completed_control_steps

    def get_current_episode_reward(self) -> float:
        return self._current_episode_reward

    def set_current_episode_reward(self, current_episode_reward: float) -> None:
        self._current_episode_reward = current_episode_reward

    def get_finished_episode_rewards(self) -> list[float]:
        return self._finished_episode_rewards

    def set_finished_episode_rewards(
        self,
        finished_episode_rewards: list[float],
    ) -> None:
        self._finished_episode_rewards = finished_episode_rewards

    def get_best_evaluation_score(self) -> float:
        return self._best_evaluation_score

    def set_best_evaluation_score(self, best_evaluation_score: float) -> None:
        self._best_evaluation_score = best_evaluation_score

    def get_best_network_weights(self) -> dict[str, torch.Tensor]:
        return self._best_network_weights

    def set_best_network_weights(
        self,
        best_network_weights: dict[str, torch.Tensor],
    ) -> None:
        self._best_network_weights = best_network_weights

    def get_completed_ppo_updates(self) -> int:
        return self._completed_ppo_updates

    def set_completed_ppo_updates(self, completed_ppo_updates: int) -> None:
        self._completed_ppo_updates = completed_ppo_updates

    def add_step_reward(self, reward: float) -> None:
        self.set_current_episode_reward(self.get_current_episode_reward() + reward)
        self.set_completed_control_steps(self.get_completed_control_steps() + 1)

    def finish_episode(self) -> float:
        finished_episode_rewards = self.get_finished_episode_rewards()
        finished_episode_rewards.append(self.get_current_episode_reward())
        average_recent_reward = float(np.mean(finished_episode_rewards[-20:]))
        self.set_current_episode_reward(0.0)
        return average_recent_reward

    def mark_ppo_update(self) -> None:
        self.set_completed_ppo_updates(self.get_completed_ppo_updates() + 1)

    def should_evaluate(self, evaluation_interval: int, total_timesteps: int) -> bool:
        return (
            self.get_completed_ppo_updates() % evaluation_interval == 0
            or self.get_completed_control_steps() >= total_timesteps
        )

    def update_best_if_improved(
        self,
        evaluation_score: float,
        network_state_dict: dict[str, torch.Tensor],
    ) -> bool:
        if evaluation_score <= self.get_best_evaluation_score():
            return False
        self.set_best_evaluation_score(evaluation_score)
        self.set_best_network_weights(copy.deepcopy(network_state_dict))
        return True
