from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class RolloutBatches:
    observation_batch: torch.Tensor
    raw_action_batch: torch.Tensor
    old_log_probability_batch: torch.Tensor
    reward_batch: torch.Tensor
    termination_batch: torch.Tensor
    value_batch: torch.Tensor
    next_value_batch: torch.Tensor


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
        self.value_buffer: list[float] = []
        self.next_value_buffer: list[float] = []

    def append(
        self,
        observation: np.ndarray,
        raw_action: np.ndarray,
        log_probability: float,
        reward: float,
        terminated: bool,
        value: float,
        next_value: float,
    ) -> None:
        self.observation_buffer.append(np.asarray(observation, dtype=np.float32))
        self.raw_action_buffer.append(np.asarray(raw_action, dtype=np.float32))
        self.log_probability_buffer.append(float(log_probability))
        self.reward_buffer.append(float(reward))
        self.termination_buffer.append(float(terminated))
        self.value_buffer.append(float(value))
        self.next_value_buffer.append(float(next_value))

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
            old_log_probability_batch=torch.as_tensor(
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
            value_batch=torch.as_tensor(
                self.value_buffer,
                dtype=torch.float32,
                device=device,
            ),
            next_value_batch=torch.as_tensor(
                self.next_value_buffer,
                dtype=torch.float32,
                device=device,
            ),
        )
