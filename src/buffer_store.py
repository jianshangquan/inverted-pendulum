from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class RolloutBatches:
    """Torch tensors for one PPO rollout, ready for GAE and policy update."""

    observation_batch: torch.Tensor
    """States ``s_t``, shape ``(T, obs_dim)``."""

    raw_action_batch: torch.Tensor
    """Pre-tanh actions sampled from the policy, shape ``(T, act_dim)``."""

    log_probability_batch: torch.Tensor
    """Log-probs of those actions under the behavior policy, shape ``(T,)``."""

    reward_batch: torch.Tensor
    """Step rewards ``r_t``, shape ``(T,)``."""

    termination_batch: torch.Tensor
    """Episode-end flags (1.0 if terminated, else 0.0), shape ``(T,)``."""

    critic_value_batch: torch.Tensor
    """Critic values ``V(s_t)`` at sample time, shape ``(T,)``."""

    next_critic_value_batch: torch.Tensor
    """Critic values ``V(s_{t+1})`` (0.0 if terminated), shape ``(T,)``."""


class BufferStore:
    """Collect one PPO rollout, then pack it into Torch tensor batches."""

    def __init__(self) -> None:
        self.clear()

    def clear(self) -> None:
        self.observation_buffer: list[np.ndarray] = []
        self.raw_action_buffer: list[np.ndarray] = []
        self.log_probability_buffer: list[float] = []
        self.reward_buffer: list[float] = []
        self.termination_buffer: list[float] = []
        self.critic_value_buffer: list[float] = []
        self.next_critic_value_buffer: list[float] = []

    def append(
        self,
        observation: np.ndarray,
        raw_action: np.ndarray,
        log_probability: float,
        reward: float,
        terminated: bool,
        critic_value: float,
        next_critic_value: float,
    ) -> None:
        self.observation_buffer.append(np.asarray(observation, dtype=np.float32))
        self.raw_action_buffer.append(np.asarray(raw_action, dtype=np.float32))
        self.log_probability_buffer.append(float(log_probability))
        self.reward_buffer.append(float(reward))
        self.termination_buffer.append(float(terminated))
        self.critic_value_buffer.append(float(critic_value))
        self.next_critic_value_buffer.append(float(next_critic_value))

    def to_batches(self, device: torch.device) -> RolloutBatches:
        return RolloutBatches(
            observation_batch=torch.as_tensor(
                np.array(self.observation_buffer),
                dtype=torch.float32,
                device=device,
            ),
            raw_action_batch=torch.as_tensor(
                np.array(self.raw_action_buffer),
                dtype=torch.float32,
                device=device,
            ),
            log_probability_batch=torch.as_tensor(
                self.log_probability_buffer,
                dtype=torch.float32,
                device=device,
            ),
            reward_batch=torch.as_tensor(
                self.reward_buffer,
                dtype=torch.float32,
                device=device,
            ),
            termination_batch=torch.as_tensor(
                self.termination_buffer,
                dtype=torch.float32,
                device=device,
            ),
            critic_value_batch=torch.as_tensor(
                self.critic_value_buffer,
                dtype=torch.float32,
                device=device,
            ),
            next_critic_value_batch=torch.as_tensor(
                self.next_critic_value_buffer,
                dtype=torch.float32,
                device=device,
            ),
        )
