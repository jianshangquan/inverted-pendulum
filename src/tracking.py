from __future__ import annotations

import copy

import numpy as np
import torch


class Tracking:
    # Keeps simple training progress numbers:
    # - how many control steps we finished
    # - current / recent episode rewards
    # - best evaluation score and its network weights
    # - how many PPO updates we finished

    def __init__(self, initial_network_weights: dict[str, torch.Tensor]) -> None:
        self._completed_control_steps = 0
        self._current_episode_reward = 0.0
        self._finished_episode_rewards: list[float] = []
        self._best_evaluation_score = float("-inf")
        self._best_network_weights = copy.deepcopy(initial_network_weights)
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
        self, finished_episode_rewards: list[float]
    ) -> None:
        self._finished_episode_rewards = finished_episode_rewards

    def get_best_evaluation_score(self) -> float:
        return self._best_evaluation_score

    def set_best_evaluation_score(self, best_evaluation_score: float) -> None:
        self._best_evaluation_score = best_evaluation_score

    def get_best_network_weights(self) -> dict[str, torch.Tensor]:
        return self._best_network_weights

    def set_best_network_weights(
        self, best_network_weights: dict[str, torch.Tensor]
    ) -> None:
        self._best_network_weights = best_network_weights

    def get_completed_ppo_updates(self) -> int:
        return self._completed_ppo_updates

    def set_completed_ppo_updates(self, completed_ppo_updates: int) -> None:
        self._completed_ppo_updates = completed_ppo_updates

    def add_step_reward(self, reward: float) -> None:
        # Add this step's reward into the current episode total.
        # (Control-step counting is updated separately in train.py.)
        new_total = self.get_current_episode_reward() + reward
        self.set_current_episode_reward(new_total)

    def finish_episode(self) -> float:
        # Store the finished episode reward and reset the running total.
        finished_episode_rewards = self.get_finished_episode_rewards()
        finished_episode_rewards.append(self.get_current_episode_reward())

        # Average of the last 20 episodes (useful progress signal)
        recent_rewards = finished_episode_rewards[-20:]
        average_recent_reward = float(np.mean(recent_rewards))

        self.set_current_episode_reward(0.0)
        return average_recent_reward

    def mark_ppo_update(self) -> None:
        # Count one finished learning update.
        new_count = self.get_completed_ppo_updates() + 1
        self.set_completed_ppo_updates(new_count)

    def should_evaluate(self, evaluation_interval: int, total_timesteps: int) -> bool:
        # Evaluate every N PPO updates, and also once at the very end.
        update_count = self.get_completed_ppo_updates()
        finished_all_steps = self.get_completed_control_steps() >= total_timesteps
        return (update_count % evaluation_interval == 0) or finished_all_steps

    def update_best_if_improved(
        self,
        evaluation_score: float,
        network_state_dict: dict[str, torch.Tensor],
    ) -> bool:
        # Keep a copy of the best network we have seen so far.
        if evaluation_score <= self.get_best_evaluation_score():
            return False

        self.set_best_evaluation_score(evaluation_score)
        self.set_best_network_weights(copy.deepcopy(network_state_dict))
        return True
