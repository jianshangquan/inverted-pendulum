from __future__ import annotations

import torch

from config import GAE_LAMBDA, GAMMA


def calculate_gae(
    # reward_batch[t] is the immediate reward collected at time step t.
    reward_batch: torch.Tensor,
    # termination_batch[t] is 1.0 when the episode truly ended at step t, and
    # 0.0 when the episode continued or only hit a time limit.
    termination_batch: torch.Tensor,
    # value_batch[t] is the critic's prediction V(s_t), meaning "how much future
    # reward the critic expected from the current state before seeing the result."
    value_batch: torch.Tensor,
    # next_value_batch[t] is the critic's prediction V(s_{t+1}), or 0.0 after a
    # true termination. It estimates the future after this step.
    next_value_batch: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Calculate Generalized Advantage Estimation for one rollout.

    Objective: turn collected rewards and critic predictions into the actor's
    advantage target and the critic's return target.

    How it works: walk backward through the rollout so each step can include
    credit from later steps, while true terminations cut off future credit.
    """
    # advantage_batch will store one advantage value per rollout step.
    # Advantage means "was the action better or worse than the critic expected?"
    advantage_batch = torch.zeros_like(reward_batch)
    # credit_from_later_steps carries advantage information backward through
    # time. At the final step there are no later steps yet, so it starts at 0.
    credit_from_later_steps = 0.0

    # GAE is computed backward. Later rewards affect earlier decisions, so the
    # loop starts from the last rollout step and moves toward the first.
    for time_index in reversed(range(len(reward_batch))):
        # A fall cuts future credit. next_value_batch is already 0 after a fall,
        # or the critic value of the next state after a timeout or continue.
        # If termination_batch is 1.0, next_state_still_counts becomes 0.0 and
        # future credit is blocked. If termination_batch is 0.0, it becomes 1.0.
        next_state_still_counts = 1.0 - termination_batch[time_index]
        # This is the one-step temporal-difference error:
        # actual reward now + discounted expected future value - expected value now.
        # If it is positive, the step was better than the critic expected. If it
        # is negative, the step was worse than expected.
        better_than_expected = (
            # Immediate reward from the environment at this time step.
            reward_batch[time_index]
            # Add discounted next-state value, but only if the next state still
            # counts. GAMMA is the discount factor: with GAMMA = 0.99, future
            # value is still important, but worth slightly less than reward now.
            # A true termination multiplies this term by 0.
            + GAMMA * next_value_batch[time_index] * next_state_still_counts
            # Subtract the critic's old estimate for the current state.
            - value_batch[time_index]
        )
        # Combine this step's one-step surprise with later-step credit. GAMMA
        # discounts future credit. GAE_LAMBDA controls how far advantage credit
        # flows backward through time. With GAE_LAMBDA = 0.95, a good or bad
        # future result still affects earlier actions, but the effect fades as
        # the future step gets farther away. Higher lambda uses longer-horizon
        # credit; lower lambda uses more local one-step credit.
        credit_from_later_steps = (
            better_than_expected
            + GAMMA * GAE_LAMBDA * next_state_still_counts * credit_from_later_steps
        )
        # Store the final advantage for this time step. PPO uses it to decide
        # whether to make the sampled action more or less likely.
        advantage_batch[time_index] = credit_from_later_steps

    # The critic should learn the full target value, not just the advantage.
    # Since advantage = return - value, rearrange to return = advantage + value.
    return_batch = advantage_batch + value_batch
    # advantage_batch trains the actor; return_batch trains the critic.
    return advantage_batch, return_batch
