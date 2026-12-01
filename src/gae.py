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
    """Calculate Generalized Advantage Estimation(GAE) for one rollout.

    Objective: turn collected rewards and critic predictions into the actor's
    advantage target and the critic's return target.

    How it works: walk backward through the rollout so each step can include
    credit from later steps, while true terminations cut off future credit.

    Small example with two rollout steps:

        reward_batch       = [1.0, 1.0]
        termination_batch  = [0.0, 1.0]
        value_batch        = [0.5, 0.5]
        next_value_batch   = [0.5, 0.0]
        GAMMA              = 0.99
        GAE_LAMBDA         = 0.95

    Formula used at each step t:

        next_state_still_counts = 1 - termination_batch[t]

        temporal_difference_error =
            reward_batch[t]
            + GAMMA * next_value_batch[t] * next_state_still_counts
            - value_batch[t]

        gae_advantage =
            temporal_difference_error
            + GAMMA * GAE_LAMBDA * next_state_still_counts * gae_advantage

        advantage_batch[t] = gae_advantage

    Work backward:

        step 1:
            next_state_still_counts = 1.0 - 1.0 = 0.0
            temporal_difference_error = 1.0 + 0.99 * 0.0 * 0.0 - 0.5
                                      = 0.5
            gae_advantage = 0.5
            advantage_batch[1] = 0.5

        step 0:
            next_state_still_counts = 1.0 - 0.0 = 1.0
            temporal_difference_error = 1.0 + 0.99 * 0.5 * 1.0 - 0.5
                                      = 0.995
            gae_advantage = 0.995 + 0.99 * 0.95 * 1.0 * 0.5
                          = 1.46525
            advantage_batch[0] = 1.46525

    Final targets:

        advantage_batch = [1.46525, 0.5]
        return_batch    = advantage_batch + value_batch
                        = [1.96525, 1.0]

    The actor uses advantage_batch. The critic uses return_batch.
    """
    # Sample inputs used in the comments below (same as the docstring):
    #   reward_batch       = [1.0, 1.0]
    #   termination_batch  = [0.0, 1.0]
    #   value_batch        = [0.5, 0.5]      # V(s_t)
    #   next_value_batch   = [0.5, 0.0]      # V(s_{t+1}), or 0 after fall
    #   GAMMA              = 0.99
    #   GAE_LAMBDA         = 0.95
    #
    # advantage_batch will store one advantage value per rollout step.
    # Advantage means "was the action better or worse than the critic expected?"
    # Sample start: advantage_batch = [0.0, 0.0]
    advantage_batch = torch.zeros_like(reward_batch)
    # gae_advantage carries advantage information backward through time. At the
    # final step there are no later steps yet, so it starts at 0.
    # Sample start: gae_advantage = 0.0
    gae_advantage = 0.0

    # GAE is computed backward. Later rewards affect earlier decisions, so the
    # loop starts from the last rollout step and moves toward the first.
    # Sample loop order for 2 steps: time_index = 1, then time_index = 0.
    for time_index in reversed(range(len(reward_batch))):
        # A fall cuts future credit. next_value_batch is already 0 after a fall,
        # or the critic value of the next state after a timeout or continue.
        # If termination_batch is 1.0, next_state_still_counts becomes 0.0 and
        # future credit is blocked. If termination_batch is 0.0, it becomes 1.0.
        # Sample step 1: 1.0 - 1.0 = 0.0  (episode ended, block future)
        # Sample step 0: 1.0 - 0.0 = 1.0  (episode continues)
        next_state_still_counts = 1.0 - termination_batch[time_index]
        # This is the one-step temporal-difference error:
        # actual reward now + discounted expected future value - expected value now.
        # If it is positive, the step was better than the critic expected. If it
        # is negative, the step was worse than expected.
        #
        # Sample step 1:
        #   1.0 + 0.99 * 0.0 * 0.0 - 0.5 = 0.5
        # Sample step 0:
        #   1.0 + 0.99 * 0.5 * 1.0 - 0.5 = 0.995
        temporal_difference_error = (
            # Immediate reward from the environment at this time step.
            # Sample: reward_batch[1] = 1.0, reward_batch[0] = 1.0
            reward_batch[time_index]
            # Add discounted next-state value, but only if the next state still
            # counts. GAMMA is the discount factor: with GAMMA = 0.99, future
            # value is still important, but worth slightly less than reward now.
            # A true termination multiplies this term by 0.
            # Sample step 1: 0.99 * 0.0 * 0.0 = 0.0
            # Sample step 0: 0.99 * 0.5 * 1.0 = 0.495
            + GAMMA * next_value_batch[time_index] * next_state_still_counts
            # Subtract the critic's old estimate for the current state.
            # Sample: value_batch[1] = 0.5, value_batch[0] = 0.5
            - value_batch[time_index]
        )
        # Combine this step's one-step surprise with later-step credit. GAMMA
        # discounts future credit. GAE_LAMBDA controls how far advantage credit
        # flows backward through time. With GAE_LAMBDA = 0.95, a good or bad
        # future result still affects earlier actions, but the effect fades as
        # the future step gets farther away. Higher lambda uses longer-horizon
        # credit; lower lambda uses more local one-step credit.
        #
        # Sample step 1:
        #   gae_advantage = 0.5 + 0.99 * 0.95 * 0.0 * 0.0 = 0.5
        # Sample step 0:
        #   gae_advantage = 0.995 + 0.99 * 0.95 * 1.0 * 0.5 = 1.46525
        gae_advantage = (
            temporal_difference_error
            + GAMMA * GAE_LAMBDA * next_state_still_counts * gae_advantage
        )
        # Store the final advantage for this time step. PPO uses it to decide
        # whether to make the sampled action more or less likely.
        # Sample after step 1: advantage_batch = [0.0, 0.5]
        # Sample after step 0: advantage_batch = [1.46525, 0.5]
        advantage_batch[time_index] = gae_advantage

    # The critic should learn the full target value, not just the advantage.
    # Since advantage = return - value, rearrange to return = advantage + value.
    # Sample:
    #   return_batch = [1.46525, 0.5] + [0.5, 0.5] = [1.96525, 1.0]
    return_batch = advantage_batch + value_batch
    #
    # V(s) meaning:
    #   V = Value function (the critic network's output)
    #   s = state / observation (pole angle, cart position, velocities, ...)
    #   V(s) = "From this state, how much total future reward do I expect?"
    #
    # It is NOT the immediate reward from one step.
    # Example: if the pole is almost upright and stable, V(s) might be high
    # (many good rewards still expected). If the cart is about to fall off,
    # V(s) might be low.
    #
    # In this file:
    #   value_batch[t]      = V(s_t)      stored during rollout
    #   next_value_batch[t] = V(s_{t+1})  or 0 after true termination
    #   return_batch[t]     = better target for what V(s_t) should become
    #
    # မြန်မာ: V(s) က critic က state တစ်ခုကနေ အနာဂတ် reward စုစုပေါင်း
    # ဘယ်လောက်ရမယ်လို့ခန့်မှန်းထားတာ။ immediate reward တစ်ခုတည်း မဟုတ်ဘူး။
    #
    # What these two batches mean:
    #
    #   advantage_batch  -> actor learning signal
    #                       "Was this action better/worse than V(s) expected?"
    #                       > 0: make this action more likely
    #                       < 0: make this action less likely
    #
    #   return_batch     -> critic learning target
    #                       "What should V(s) have been?"
    #                       return = advantage + V(s)
    #
    # Example from the docstring above:
    #
    #   | step | advantage_batch | value_batch = V(s) | return_batch (= adv + V) |
    #   |------|-----------------|--------------------|--------------------------|
    #   | 0    | 1.46525         | 0.5                | 1.96525                  |
    #   | 1    | 0.5             | 0.5                | 1.0                      |
    #
    # Actor uses advantage_batch. Critic uses return_batch.
    # မြန်မာ: advantage_batch က actor အတွက် "ဒီ action ကောင်း/ဆိုး" signal။
    # return_batch က critic အတွက် "V(s) ဘယ်လောက်ဖြစ်သင့်လဲ" target။
    return advantage_batch, return_batch
