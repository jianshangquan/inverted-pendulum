from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class RolloutBatches:
    # All rollout data packed into torch tensors for learning.
    # T = number of control steps collected (usually 2048).

    observation_batch: torch.Tensor
    # States s_t. Shape: (T, 5)

    raw_action_batch: torch.Tensor
    # Actions before tanh. Shape: (T, 1)

    log_probability_batch: torch.Tensor
    # How likely each action was under the old policy. Shape: (T,)

    reward_batch: torch.Tensor
    # Reward at each step. Shape: (T,)

    termination_batch: torch.Tensor
    # 1.0 if the episode truly ended, else 0.0. Shape: (T,)

    critic_value_batch: torch.Tensor
    # Critic guess V(s_t). Shape: (T,)

    next_critic_value_batch: torch.Tensor
    # Critic guess V(s_{t+1}), or 0.0 after a true fall. Shape: (T,)


class BufferStore:
    # Temporary storage for one rollout.
    #
    # During collection we append Python lists.
    # After the rollout is full, to_batches() converts them to tensors.

    def __init__(self) -> None:
        self.clear()

    def clear(self) -> None:
        # Start a new empty rollout.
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
        # Save one control step of experience.
        self.observation_buffer.append(np.asarray(observation, dtype=np.float32))
        self.raw_action_buffer.append(np.asarray(raw_action, dtype=np.float32))
        self.log_probability_buffer.append(float(log_probability))
        self.reward_buffer.append(float(reward))
        self.termination_buffer.append(float(terminated))
        self.critic_value_buffer.append(float(critic_value))
        self.next_critic_value_buffer.append(float(next_critic_value))

    def to_batches(self, device: torch.device) -> RolloutBatches:
        # Convert the Python lists into one torch tensor per field.
        observation_batch = torch.as_tensor(
            np.array(self.observation_buffer),
            dtype=torch.float32,
            device=device,
        )
        raw_action_batch = torch.as_tensor(
            np.array(self.raw_action_buffer),
            dtype=torch.float32,
            device=device,
        )
        log_probability_batch = torch.as_tensor(
            self.log_probability_buffer,
            dtype=torch.float32,
            device=device,
        )
        reward_batch = torch.as_tensor(
            self.reward_buffer,
            dtype=torch.float32,
            device=device,
        )
        termination_batch = torch.as_tensor(
            self.termination_buffer,
            dtype=torch.float32,
            device=device,
        )
        critic_value_batch = torch.as_tensor(
            self.critic_value_buffer,
            dtype=torch.float32,
            device=device,
        )
        next_critic_value_batch = torch.as_tensor(
            self.next_critic_value_buffer,
            dtype=torch.float32,
            device=device,
        )

        return RolloutBatches(
            observation_batch=observation_batch,
            raw_action_batch=raw_action_batch,
            log_probability_batch=log_probability_batch,
            reward_batch=reward_batch,
            termination_batch=termination_batch,
            critic_value_batch=critic_value_batch,
            next_critic_value_batch=next_critic_value_batch,
        )
