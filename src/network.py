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
        # Learn log(std), not std directly. std must stay positive, but a raw
        # learned std parameter could become zero or negative. exp(log_std)
        # always gives a valid positive std while still letting training adjust it.
        self.actor_log_std = nn.Parameter(torch.full((ACTION_SIZE,), INITIAL_LOG_STD))
        self.critic = nn.Linear(HIDDEN_SIZE, 1)

    def forward(self, observation: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        shared_features = self.shared(observation)
        action_mean = self.actor_mean(shared_features)
        state_value = self.critic(shared_features)
        return action_mean, state_value




    # This function is the Actor's action-selection mechanism in PPO.
    
    # Its job is to:
    # 1. Receive the current pole state.
    # 2. Predict the Gaussian distribution's mean.
    # 3. Get the standard deviation.
    # 4. Construct a Gaussian distribution.
    # 5. Sample an action.
    # 6. Apply tanh to limit the action between -1 and +1.
    # 7. Calculate the action's log probability.
    # 8. Return the action and other information needed for PPO training.
    # Let's go through every line using numerical examples.
    def get_action_and_value(
        self,
        observation: torch.Tensor,
        raw_action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        action_mean, state_value = self(observation) # call the forward method
        # Convert the learned log standard deviation into the actual standard
        # deviation used by the Gaussian. This std is shared across states, then
        # expanded to match the action_mean batch shape.
        action_standard_deviation = torch.exp(self.actor_log_std).expand_as(action_mean)
        # Build a Normal (Gaussian) policy around the predicted mean force.
        # Most samples land near action_mean; action_standard_deviation sets how wide the noise is.
        action_distribution = Normal(action_mean, action_standard_deviation)

        if raw_action is None:
            # rsample() draws a random action from the Normal distribution.
            # Unlike sample(), it uses the reparameterization trick so gradients
            # can still flow through the sampled action during learning.
            # If raw_action is already given, we are re-scoring an old action in PPO.
            raw_action = action_distribution.rsample()

        # Squash the unbounded Gaussian sample into (-1, 1) for the cart force command.
        # MuJoCo expects an action in that range; tanh keeps every sample inside it.
        squashed_action = torch.tanh(raw_action)
        # log_prob(raw_action) returns log(P(raw_action | current policy)).
        # In plain words: score how likely this push was under the current Normal.
        # Bigger (less negative) means more likely. PPO later compares new vs old scores.
        # The log is what training actually needs: the probability ratio
        # π_new / π_old becomes exp(log_new - log_old), a subtraction instead of a
        # division. Raw Gaussian densities are tiny and underflow when multiplied
        # across action dims; logs stay in a usable range and turn that product into a sum.
        log_probability = action_distribution.log_prob(raw_action)
        # tanh changes the probability of the action, so correct the log_prob.
        # Without this, PPO would score the unbounded raw_action, not the (-1, 1) force.
        # a = tanh(u), and da/du = 1 - a^2, so
        # log P(a) = log P(u) - log(1 - a^2). This line is that second term.
        # Near a = 0, tanh is almost linear (1 - a^2 ≈ 1, log ≈ 0), so the
        # correction is tiny. Near ±1, tanh flattens and packs a wide range of u
        # into a thin slice of a, which raises P(a); log(1 - a^2) is largely
        # negative, and subtracting it increases the score.
        # 1e-6 keeps the log argument off zero when squashed_action is near ±1.
        tanh_correction = torch.log(1.0 - squashed_action.pow(2) + 1e-6)
        # Apply the tanh correction, then sum over action dims into one score per sample.
        log_probability = (log_probability - tanh_correction).sum(dim=-1)
        # Entropy measures how random the policy still is. PPO adds a small bonus for this
        # so the agent keeps exploring instead of collapsing to one fixed push.
        entropy = action_distribution.entropy().sum(dim=-1)

        return (
            squashed_action,
            raw_action,
            log_probability,
            entropy,
            state_value.squeeze(-1),
        )

    def act_deterministic(self, observation: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        action_mean, state_value = self(observation)
        squashed_action = torch.tanh(action_mean)
        return squashed_action, state_value.squeeze(-1)
