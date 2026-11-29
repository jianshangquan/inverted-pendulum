from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Normal

from config import ACTION_SIZE, HIDDEN_SIZE, INITIAL_LOG_STD, OBSERVATION_SIZE


class ActorCritic(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(OBSERVATION_SIZE, HIDDEN_SIZE),
            nn.Tanh(),
            nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE),
            nn.Tanh(),
        )
        self.actor_mean = nn.Linear(HIDDEN_SIZE, ACTION_SIZE)
        self.actor_log_std = nn.Parameter(torch.full((ACTION_SIZE,), INITIAL_LOG_STD))
        self.critic = nn.Linear(HIDDEN_SIZE, 1)

    def forward(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.shared(state)
        mean = self.actor_mean(features)
        value = self.critic(features)
        return mean, value

    def get_action_and_value(
        self,
        state: torch.Tensor,
        raw_action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, value = self(state)
        std = torch.exp(self.actor_log_std).expand_as(mean)
        distribution = Normal(mean, std)

        if raw_action is None:
            raw_action = distribution.rsample()

        action = torch.tanh(raw_action)
        log_prob = distribution.log_prob(raw_action)
        correction = torch.log(1.0 - action.pow(2) + 1e-6)
        log_prob = (log_prob - correction).sum(dim=-1)
        entropy = distribution.entropy().sum(dim=-1)

        return action, raw_action, log_prob, entropy, value.squeeze(-1)

    def act_deterministic(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, value = self(state)
        action = torch.tanh(mean)
        return action, value.squeeze(-1)
