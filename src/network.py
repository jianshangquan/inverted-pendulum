from __future__ import annotations

import torch
from torch import nn
from torch.distributions import Normal

from config import ACTION_SIZE, HIDDEN_SIZE, INITIAL_LOG_STD, OBSERVATION_SIZE


class ActorCriticNetwork(nn.Module):
    # One neural network with two jobs:
    # 1) Actor  -> choose an action (push left/right)
    # 2) Critic -> guess how good the current state is: V(s)

    def __init__(self) -> None:
        super().__init__()

        # Shared layers: turn the observation into useful features
        self.shared = nn.Sequential(
            nn.Linear(OBSERVATION_SIZE, HIDDEN_SIZE),
            nn.Tanh(),
            nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE),
            nn.Tanh(),
        )

        # Actor head: predicts the mean of a Gaussian action distribution
        self.actor_mean = nn.Linear(HIDDEN_SIZE, ACTION_SIZE)

        # Actor noise size (learned as log(std), then converted with exp)
        # Using log(std) keeps std always positive.
        self.actor_log_std = nn.Parameter(
            torch.full((ACTION_SIZE,), INITIAL_LOG_STD)
        )

        # Critic head: predicts V(s), one number per state
        self.critic = nn.Linear(HIDDEN_SIZE, 1)

    def forward(
        self, observation: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Shared body
        shared_features = self.shared(observation)

        # Actor output: preferred raw action mean
        action_mean = self.actor_mean(shared_features)

        # Critic output: estimated future reward from this state
        critic_value = self.critic(shared_features)

        return action_mean, critic_value

    def predict_action_and_critic_value(
        self,
        observation: torch.Tensor,
        raw_action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # Used in two modes:
        # 1) rollout: raw_action=None  -> sample a new action
        # 2) PPO update: raw_action given -> re-score an old action

        # Step 1: get actor mean and critic value
        action_mean, critic_value = self(observation)

        # Step 2: build a Gaussian around that mean
        action_standard_deviation = torch.exp(self.actor_log_std).expand_as(
            action_mean
        )
        action_distribution = Normal(action_mean, action_standard_deviation)

        # Step 3: sample a new action, or keep the old one
        if raw_action is None:
            raw_action = action_distribution.rsample()

        # Step 4: squash into [-1, 1] for MuJoCo
        squashed_action = torch.tanh(raw_action)

        # Step 5: score the action (with tanh correction)
        log_probability = action_distribution.log_prob(raw_action)
        tanh_correction = torch.log(1.0 - squashed_action.pow(2) + 1e-6)
        log_probability = (log_probability - tanh_correction).sum(dim=-1)

        # Step 6: entropy = "how random is the policy right now?"
        entropy = action_distribution.entropy().sum(dim=-1)

        # critic_value shape is (batch, 1) -> squeeze to (batch,)
        return (
            squashed_action,
            raw_action,
            log_probability,
            entropy,
            critic_value.squeeze(-1),
        )

    def predict_critic_value(self, observation: torch.Tensor) -> torch.Tensor:
        # Only ask the critic for V(s). No action sampling.
        # Used for GAE bootstrap of the next state.
        _, critic_value = self(observation)
        return critic_value.squeeze(-1)

    def act_deterministic(
        self, observation: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Evaluation / playback mode:
        # do not sample noise, just use the mean action.
        action_mean, critic_value = self(observation)
        squashed_action = torch.tanh(action_mean)
        return squashed_action, critic_value.squeeze(-1)
