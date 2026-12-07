from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn, optim

from action import to_numpy_action
from buffer_store import BufferStore, RolloutBatches
from checkpoint import Checkpoint
from config import (
    BALANCE_ANGLE_SPREAD,
    BALANCE_TIMESTEPS,
    CHECKPOINT_PATH,
    CLIP_EPSILON,
    CONTROL_TIMESTEP,
    DOWNWARD_ANGLE_NOISE,
    ENTROPY_COEFFICIENT,
    EVALUATION_INTERVAL,
    EVALUATION_UPRIGHT_ANGLE,
    GAE_LAMBDA,
    GAMMA,
    LEARNING_RATE,
    MAX_GRAD_NORM,
    MINIBATCH_SIZE,
    ROLLOUT_STEPS,
    SEED,
    TOTAL_TIMESTEPS,
    UPDATE_EPOCHS,
    VALUE_COEFFICIENT,
    WIDEN_TIMESTEPS,
)
from device import Device
from env import CartPoleEnv, wrap
from network import ActorCriticNetwork
from observation_value import ObservationValue
from tracking import Tracking


class Train:
    """Train the PPO actor-critic network.

    မြန်မာ: PPO actor-critic network ကို train လုပ်တဲ့ main class ဖြစ်တယ်။
    Environment ကနေ rollout data စု၊ GAE နဲ့ advantage/return တွက်၊ PPO update
    လုပ်၊ evaluation score ကောင်းလာရင် checkpoint သိမ်းတယ်။

    Sample values during one normal run:

        total_timesteps = 2_000_000
        seed = 42
        checkpoint_path = output/cartpole.pt
        selected_device = cpu, cuda, or mps
        completed_control_steps = 0, 2048, 4096, ... until total_timesteps
        completed_ppo_updates = 0, 1, 2, ...
        current_episode_reward = 0.0, then maybe 32.5, 800.0, 2500.0
        finished_episode_rewards = [-15.2, 2860.4, 125.7, ...]

    Sample values inside one rollout step:

        observation shape = (5,)
        observation_as_tensor shape = (1, 5)
        action shape = (1, 1), example [[0.35]]
        raw_action shape = (1, 1), example [[0.37]]
        log_probability shape = (1,), example [-0.82]
        value_estimate shape = (1,), example [12.4]
        reward = -15.0, 0.8, 120.5, ...
        terminated = False or True
        truncated = False or True
        next_critic_value = 0.0 after true termination, otherwise V(next_state)

    Sample values after converting rollout buffers into batches:

        observation_batch shape = (2048, 5)
        raw_action_batch shape = (2048, 1)
        log_probability_batch shape = (2048,)
        reward_batch shape = (2048,)
        termination_batch shape = (2048,), values like 0.0 or 1.0
        critic_value_batch shape = (2048,)
        next_critic_value_batch shape = (2048,)
        advantage_batch shape = (2048,)
        return_batch shape = (2048,)

    PPO uses the rollout batch to update the network. Evaluation periodically
    checks the deterministic policy from the downward starting position.

    မြန်မာ: rollout batch ဆိုတာ environment ထဲမှာ action အများကြီးစမ်းပြီး
    သိမ်းထားတဲ့ data အစုပါ။ PPO က အဲဒီ batch ကိုသုံးပြီး network weight တွေကို
    update လုပ်တယ်။
    """

    def __init__(
        self,
        total_timesteps: int = TOTAL_TIMESTEPS,
        seed: int = SEED,
        checkpoint_path: Path = CHECKPOINT_PATH,
        initial_network: ActorCriticNetwork | None = None,
    ) -> None:
        torch.manual_seed(seed)
        np.random.seed(seed)

        self.total_timesteps = total_timesteps
        self.checkpoint = Checkpoint(checkpoint_path)
        self.device = Device.training_device()
        self.environment = CartPoleEnv()
        self.evaluation_environment = CartPoleEnv()
        self.network: ActorCriticNetwork = (
            initial_network.to(self.device)
            if initial_network is not None
            else ActorCriticNetwork().to(self.device)
        )
        self.network.train()
        self.optimizer: optim.Optimizer = optim.Adam(
            self.network.parameters(),
            lr=LEARNING_RATE,
        )
        self.tracking = Tracking(self.network.state_dict())
        self.buffer_store = BufferStore()

    def sample_start_angle(self, completed_steps: int) -> float:
        if completed_steps < BALANCE_TIMESTEPS:
            return float(np.random.uniform(-BALANCE_ANGLE_SPREAD, BALANCE_ANGLE_SPREAD))
        if completed_steps < BALANCE_TIMESTEPS + WIDEN_TIMESTEPS:
            widening_progress = (completed_steps - BALANCE_TIMESTEPS) / WIDEN_TIMESTEPS
            angle_spread = BALANCE_ANGLE_SPREAD + widening_progress * (
                np.pi - BALANCE_ANGLE_SPREAD
            )
            return float(np.random.uniform(-angle_spread, angle_spread))
        return float(
            np.pi + np.random.uniform(-DOWNWARD_ANGLE_NOISE, DOWNWARD_ANGLE_NOISE)
        )

    def evaluate_from_downward(self, evaluation_episode_count: int = 3) -> float:
        was_in_training_mode = self.network.training
        self.network.eval()
        evaluation_scores: list[float] = []
        try:
            for _ in range(evaluation_episode_count):
                self.evaluation_environment.reset(pole_angle=np.pi)
                observation = self.evaluation_environment.get_observation()
                upright_history: list[float] = []
                for _ in range(self.evaluation_environment.max_episode_steps):
                    observation_as_tensor = observation.to_tensor(self.device)
                    with torch.no_grad():
                        action, _ = self.network.act_deterministic(
                            observation_as_tensor
                        )
                    observation, _, terminated, truncated, _ = (
                        self.evaluation_environment.step(to_numpy_action(action))
                    )
                    pole_angle = wrap(self.evaluation_environment.get_raw_pole_angle())
                    upright_history.append(
                        float(abs(pole_angle) < EVALUATION_UPRIGHT_ANGLE)
                    )
                    if terminated or truncated:
                        break
                final_window = upright_history[-200:]
                evaluation_scores.append(
                    float(np.mean(final_window)) if final_window else 0.0
                )
        finally:
            self.network.train(was_in_training_mode)
        return float(np.mean(evaluation_scores))

    def calculate_gae(
        self,
        batches: RolloutBatches,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Calculate Generalized Advantage Estimation(GAE) for one rollout.

        Objective: turn collected rewards and critic predictions into the actor's
        advantage target and the critic's return target.

        How it works: walk backward through the rollout so each step can include
        credit from later steps, while true terminations cut off future credit.

        Longer example with four rollout steps.

        Story: the pole looks okay for a while, then falls on the last step.

            batches.reward_batch       = [2.0, 1.5, 0.5, -10.0]
            batches.termination_batch  = [0.0, 0.0, 0.0,  1.0]
            batches.critic_value_batch        = [3.0, 2.5, 1.0,  0.2]   # V(s_t)
            batches.next_critic_value_batch   = [2.5, 1.0, 0.2,  0.0]   # V(s_{t+1}), 0 after fall
            GAMMA                      = 0.99
            GAE_LAMBDA                 = 0.95

        What each index means:

            | t | reward | terminated | V(s_t) | V(s_{t+1}) | story                    |
            |---|--------|------------|--------|------------|--------------------------|
            | 0 | 2.0    | 0.0        | 3.0    | 2.5        | continue, looking good   |
            | 1 | 1.5    | 0.0        | 2.5    | 1.0        | continue, still okay     |
            | 2 | 0.5    | 0.0        | 1.0    | 0.2        | continue, getting worse  |
            | 3 | -10.0  | 1.0        | 0.2    | 0.0        | fall, episode ends       |

        Formula used at each step t:

            next_state_still_counts = 1 - termination_batch[t]

            temporal_difference_error =
                reward_batch[t]
                + GAMMA * next_critic_value_batch[t] * next_state_still_counts
                - critic_value_batch[t]

            gae_advantage =
                temporal_difference_error
                + GAMMA * GAE_LAMBDA * next_state_still_counts * gae_advantage

            advantage_batch[t] = gae_advantage

        Work backward from the last step. Start with gae_advantage = 0.0.

            step 3 (fall):
                next_state_still_counts = 1.0 - 1.0 = 0.0
                temporal_difference_error =
                    -10.0 + 0.99 * 0.0 * 0.0 - 0.2
                  = -10.2
                gae_advantage =
                    -10.2 + 0.99 * 0.95 * 0.0 * 0.0
                  = -10.2
                advantage_batch[3] = -10.2

            step 2 (continue, but later fall will hurt this step too):
                next_state_still_counts = 1.0 - 0.0 = 1.0
                temporal_difference_error =
                    0.5 + 0.99 * 0.2 * 1.0 - 1.0
                  = 0.5 + 0.198 - 1.0
                  = -0.302
                gae_advantage =
                    -0.302 + 0.99 * 0.95 * 1.0 * (-10.2)
                  = -0.302 + (-9.5931)
                  = -9.8951
                advantage_batch[2] = -9.8951

            step 1:
                next_state_still_counts = 1.0
                temporal_difference_error =
                    1.5 + 0.99 * 1.0 * 1.0 - 2.5
                  = 1.5 + 0.99 - 2.5
                  = -0.01
                gae_advantage =
                    -0.01 + 0.99 * 0.95 * 1.0 * (-9.8951)
                  = -0.01 + (-9.30644175)
                  ≈ -9.31644175
                advantage_batch[1] ≈ -9.31644175

            step 0:
                next_state_still_counts = 1.0
                temporal_difference_error =
                    2.0 + 0.99 * 2.5 * 1.0 - 3.0
                  = 2.0 + 2.475 - 3.0
                  = 1.475
                gae_advantage =
                    1.475 + 0.99 * 0.95 * 1.0 * (-9.31644175)
                  = 1.475 + (-8.762113426)
                  ≈ -7.287113426
                advantage_batch[0] ≈ -7.287113426

        Final targets:

            advantage_batch ≈ [-7.2871, -9.3164, -9.8951, -10.2]
            return_batch    = advantage_batch + critic_value_batch
                            ≈ [-4.2871, -6.8164, -8.8951, -10.0]

        Read the result like this:

            - Step 3 is strongly negative because the immediate reward is -10 and
              the critic also overestimated the doomed state a little (0.2).
            - Steps 2, 1, and 0 also become negative even if some immediate rewards
              looked okay, because GAE carries the later fall backward through time.
            - Actor learns from advantage_batch: make those actions less likely.
            - Critic learns from return_batch: move V(s) toward these better targets.

        The actor uses advantage_batch. The critic uses return_batch.
        """
        # Longer sample used by the comments below (same story as the docstring):
        #
        # Story: pole looks okay for a few steps, then falls on the last step.
        #
        #   batches.reward_batch       = [2.0, 1.5, 0.5, -10.0]
        #   batches.termination_batch  = [0.0, 0.0, 0.0,  1.0]
        #   batches.critic_value_batch        = [3.0, 2.5, 1.0,  0.2]  # V(s_t)
        #   batches.next_critic_value_batch   = [2.5, 1.0, 0.2,  0.0]  # V(s_{t+1}); 0 after fall
        #   GAMMA                      = 0.99
        #   GAE_LAMBDA                 = 0.95
        #
        # Index meaning:
        #   t=0 continue, reward=2.0, V(s_0)=3.0, V(s_1)=2.5
        #   t=1 continue, reward=1.5, V(s_1)=2.5, V(s_2)=1.0
        #   t=2 continue, reward=0.5, V(s_2)=1.0, V(s_3)=0.2
        #   t=3 fall,     reward=-10, V(s_3)=0.2, V(s_4)=0.0 because terminated
        #
        # Loop order is backward: time_index = 3, then 2, then 1, then 0.
        # Start: gae_advantage = 0.0
        #   step 3: δ=-10.2, A=-10.2
        #   step 2: δ=-0.302, A=-9.8951
        #   step 1: δ=-0.01,  A≈-9.31644175
        #   step 0: δ=1.475,  A≈-7.287113426
        # Result:
        #   advantage_batch ≈ [-7.2871, -9.3164, -9.8951, -10.2]
        #   return_batch    ≈ [-4.2871, -6.8164, -8.8951, -10.0]
        #
        # Why later steps hurt earlier steps:
        #   Even though step 0 got reward 2.0, GAE still pulls its advantage down
        #   because the fall at step 3 is carried backward with factor
        #   (GAMMA * GAE_LAMBDA) each step: 0.99 * 0.95 = 0.9405 per step.
        #
        # advantage_batch will store one advantage value per rollout step.
        # Advantage means "was the action better or worse than the critic expected?"
        # Sample start for the 4-step example: advantage_batch = [0.0, 0.0, 0.0, 0.0]
        # batches.reward_batch[t] is the immediate reward collected at time step t.
        advantage_batch = torch.zeros_like(batches.reward_batch)
        # gae_advantage carries advantage information backward through time. At the
        # final step there are no later steps yet, so it starts at 0.
        # Sample start: gae_advantage = 0.0
        gae_advantage = 0.0

        # GAE is computed backward. Later rewards affect earlier decisions, so the
        # loop starts from the last rollout step and moves toward the first.
        # Sample loop order for the 4-step example: 3, then 2, then 1, then 0.
        for time_index in reversed(range(len(batches.reward_batch))):
            # A fall cuts future credit. batches.next_critic_value_batch is already 0 after a
            # fall, or the critic value of the next state after a timeout or continue.
            # If batches.termination_batch is 1.0, next_state_still_counts becomes 0.0
            # and future credit is blocked. If it is 0.0, it becomes 1.0.
            # Sample step 3: 1.0 - 1.0 = 0.0  (episode ended, block future)
            # Sample step 2: 1.0 - 0.0 = 1.0  (episode continues)
            # Sample step 1: 1.0 - 0.0 = 1.0
            # Sample step 0: 1.0 - 0.0 = 1.0
            # batches.termination_batch[t] is 1.0 when the episode truly ended at step t,
            # and 0.0 when the episode continued or only hit a time limit.
            next_state_still_counts = (
                1.0 - batches.termination_batch[time_index]
            )  # if next_state_still_counts = 0 when episode ended, then future credit is blocked
            # This is the one-step temporal-difference error:
            # actual reward now + discounted expected future value - expected value now.
            # If it is positive, the step was better than the critic expected. If it
            # is negative, the step was worse than expected.
            #
            # Sample step 3:
            #   -10.0 + 0.99 * 0.0 * 0.0 - 0.2 = -10.2
            # Sample step 2:
            #   0.5 + 0.99 * 0.2 * 1.0 - 1.0 = -0.302
            # Sample step 1:
            #   1.5 + 0.99 * 1.0 * 1.0 - 2.5 = -0.01
            # Sample step 0:
            #   2.0 + 0.99 * 2.5 * 1.0 - 3.0 = 1.475
            temporal_difference_error = (
                # Immediate reward from the environment at this time step.
                # Sample: batches.reward_batch = [2.0, 1.5, 0.5, -10.0]
                batches.reward_batch[time_index]
                # Add discounted next-state value, but only if the next state still
                # counts. GAMMA is the discount factor: with GAMMA = 0.99, future
                # value is still important, but worth slightly less than reward now.
                # A true termination multiplies this term by 0.
                # Sample step 3: 0.99 * 0.0 * 0.0 = 0.0
                # Sample step 2: 0.99 * 0.2 * 1.0 = 0.198
                # Sample step 1: 0.99 * 1.0 * 1.0 = 0.99
                # Sample step 0: 0.99 * 2.5 * 1.0 = 2.475
                # batches.next_critic_value_batch[t] is V(s_{t+1}), or 0.0 after true termination.
                + (
                    GAMMA
                    * batches.next_critic_value_batch[time_index]
                    * next_state_still_counts
                )
                # Subtract the critic's old estimate for the current state.
                # Sample: batches.critic_value_batch = [3.0, 2.5, 1.0, 0.2]
                # batches.critic_value_batch[t] is V(s_t): how much future reward the critic
                # expected from the current state before seeing the result.
                - batches.critic_value_batch[time_index]
            )
            # Combine this step's one-step surprise with later-step credit. GAMMA
            # discounts future credit. GAE_LAMBDA controls how far advantage credit
            # flows backward through time. With GAE_LAMBDA = 0.95, a good or bad
            # future result still affects earlier actions, but the effect fades as
            # the future step gets farther away. Higher lambda uses longer-horizon
            # credit; lower lambda uses more local one-step credit.
            #
            # Sample step 3:
            #   gae_advantage = -10.2 + 0.99 * 0.95 * 0.0 * 0.0 = -10.2
            # Sample step 2:
            #   gae_advantage = -0.302 + 0.99 * 0.95 * 1.0 * (-10.2) = -9.8951
            # Sample step 1:
            #   gae_advantage = -0.01 + 0.99 * 0.95 * 1.0 * (-9.8951) ≈ -9.31644175
            # Sample step 0:
            #   gae_advantage = 1.475 + 0.99 * 0.95 * 1.0 * (-9.31644175)
            #                 ≈ -7.287113426
            gae_advantage = (
                temporal_difference_error
                + GAMMA * GAE_LAMBDA * next_state_still_counts * gae_advantage
            )
            # Store the final advantage for this time step. PPO uses it to decide
            # whether to make the sampled action more or less likely.
            # Sample after step 3: advantage_batch = [0.0, 0.0, 0.0, -10.2]
            # Sample after step 2: advantage_batch = [0.0, 0.0, -9.8951, -10.2]
            # Sample after step 1: advantage_batch ≈ [0.0, -9.3164, -9.8951, -10.2]
            # Sample after step 0: advantage_batch ≈ [-7.2871, -9.3164, -9.8951, -10.2]
            advantage_batch[time_index] = gae_advantage

        # The critic should learn the full target value, not just the advantage.
        # Since advantage = return - value, rearrange to return = advantage + value.
        # Sample:
        #   return_batch ≈ [-7.2871, -9.3164, -9.8951, -10.2] + [3.0, 2.5, 1.0, 0.2]
        #                ≈ [-4.2871, -6.8164, -8.8951, -10.0]
        return_batch = advantage_batch + batches.critic_value_batch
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
        #   batches.critic_value_batch[t]      = V(s_t)      stored during rollout
        #   batches.next_critic_value_batch[t] = V(s_{t+1})  or 0 after true termination
        #   return_batch[t]             = better target for what V(s_t) should become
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
        # Example from the longer 4-step docstring above:
        #
        #   | step | advantage_batch | critic_value_batch = V(s) | return_batch (= adv + V) |
        #   |------|-----------------|--------------------|--------------------------|
        #   | 0    | ≈ -7.2871       | 3.0                | ≈ -4.2871                |
        #   | 1    | ≈ -9.3164       | 2.5                | ≈ -6.8164                |
        #   | 2    | -9.8951         | 1.0                | -8.8951                  |
        #   | 3    | -10.2           | 0.2                | -10.0                    |
        #
        # Actor uses advantage_batch. Critic uses return_batch.
        # မြန်မာ: advantage_batch က actor အတွက် "ဒီ action ကောင်း/ဆိုး" signal။
        # return_batch က critic အတွက် "V(s) ဘယ်လောက်ဖြစ်သင့်လဲ" target။
        return advantage_batch, return_batch

    def ppo_update(
        self,
        batches: RolloutBatches,
        # Actor target from GAE. Positive means the sampled action was better than
        # expected; negative means it was worse than expected.
        # မြန်မာ: GAE ကတွက်ထားတဲ့ actor learning signal။ positive ဆို action ကို
        # ပိုလုပ်စေချင်တယ်၊ negative ဆို လျော့စေချင်တယ်။
        advantage_batch: torch.Tensor,
        # Critic target from GAE. This is what the critic value prediction should
        # move toward.
        # မြန်မာ: critic က V(s) ကို ဘယ် target ဆီရွှေ့သင့်လဲဆိုတဲ့ return target။
        return_batch: torch.Tensor,
    ) -> None:
        """Run PPO optimization over one collected rollout.

        Objective: update the actor and critic using the rollout batch.

        How it works: shuffle rollout samples, split them into minibatches, re-score
        the old actions under the current policy, compute PPO's clipped actor loss,
        compute critic value loss, add an entropy bonus, then apply gradients.

        မြန်မာ: rollout batch တစ်ခုကို shuffle လုပ်၊ minibatch ခွဲ၊ old action တွေကို
        current policy နဲ့ probability ပြန်တွက်၊ clipped actor loss နဲ့ critic loss
        တွက်၊ entropy bonus ထည့်၊ gradient သုံးပြီး weight update လုပ်တယ်။
        """
        # Number of rollout samples available for training. With the default config,
        # this is usually ROLLOUT_STEPS = 2048, except possibly the final partial
        # rollout near the end of training.
        # မြန်မာ: training အတွက်ရှိတဲ့ rollout sample အရေအတွက်။ ပုံမှန်အားဖြင့် 2048။
        total_sample_count = len(batches.observation_batch)

        # Reuse the same collected rollout for several passes. PPO can learn more
        # from each environment sample this way.
        # မြန်မာ: rollout data တစ်ခုတည်းကို epoch အများကြီးပြန်သုံးတယ်။ ဒါကြောင့်
        # environment sample တစ်ခုချင်းကနေ ပိုပြီးသင်နိုင်တယ်။
        for _ in range(UPDATE_EPOCHS):
            # Create a random ordering of sample indices, such as [105, 7, 932, ...].
            # Shuffling prevents the network from learning only the time order of
            # the rollout and makes minibatches more mixed.
            # torch.randperm(total_sample_count) returns every index from 0 to
            # total_sample_count - 1 exactly once, but in random order. Example:
            # total_sample_count=5 can return tensor([3, 0, 4, 1, 2]).
            # "perm" is short for "permutation", which means one shuffled ordering
            # of the same items.
            # We use indexes, not the data itself, so we can gather matching
            # observations/actions/rewards from every rollout batch in the same order.
            # မြန်မာ: index တွေကို random အစီအစဉ်လုပ်တယ်။ Data ကိုကိုယ်တိုင် shuffle
            # မလုပ်ဘဲ index နဲ့ယူတာက observation/action/reward တွေကို order တူတူယူနိုင်စေတယ်။
            shuffled_sample_order = torch.randperm(
                total_sample_count,
                device=batches.observation_batch.device,
            )

            # Walk through the shuffled indices in chunks of MINIBATCH_SIZE.
            # Example with MINIBATCH_SIZE=64: indices 0:64, 64:128, ...
            # မြန်မာ: shuffled indexes တွေကို MINIBATCH_SIZE အရွယ် အပိုင်းသေးတွေခွဲပြီးသုံးတယ်။
            for minibatch_start in range(0, total_sample_count, MINIBATCH_SIZE):
                # Pick the index numbers for this minibatch.
                # မြန်မာ: ဒီ minibatch အတွက်သုံးမယ့် sample index တွေကိုရွေးတယ်။
                minibatch_indices = shuffled_sample_order[
                    minibatch_start : minibatch_start + MINIBATCH_SIZE
                ]

                # Gather the states for this minibatch.
                # မြန်မာ: ဒီ minibatch ထဲမှာပါတဲ့ observation/state တွေကိုယူတယ်။
                minibatch_observations = batches.observation_batch[minibatch_indices]
                # Gather the exact raw actions sampled during rollout.
                # မြန်မာ: rollout တုန်းက sample လုပ်ထားတဲ့ exact raw actions တွေကိုယူတယ်။
                minibatch_raw_actions = batches.raw_action_batch[minibatch_indices]
                # Gather the old log probabilities for those same actions.
                # မြန်မာ: အဲဒီ action တွေရဲ့ old log probabilities တွေကိုယူတယ်။
                minibatch_old_log_probabilities = batches.log_probability_batch[
                    minibatch_indices
                ]
                # Gather the GAE advantages for actor learning.
                # မြန်မာ: actor update အတွက် GAE advantages တွေကိုယူတယ်။
                minibatch_advantages = advantage_batch[minibatch_indices]
                # Gather the return targets for critic learning.
                # မြန်မာ: critic update အတွက် return targets တွေကိုယူတယ်။
                minibatch_returns = return_batch[minibatch_indices]

                # Re-score the old raw actions using the current network. Passing
                # minibatch_raw_actions tells predict_action_and_critic_value() not to
                # sample a new action, but to calculate how likely the old action is now.
                # We ignore squashed_action and raw_action with underscores because PPO
                # only needs new_log_probabilities, entropy, and values.
                # မြန်မာ: old raw actions တွေကို current policy နဲ့ probability
                # ပြန်တွက်တယ်။ action အသစ် sample မလုပ်ဘူး။ PPO update အတွက်
                # new_log_probabilities, entropy, new_values ပဲလိုတယ်။
                _, _, new_log_probabilities, entropy, new_values = (
                    self.network.predict_action_and_critic_value(
                        minibatch_observations,
                        minibatch_raw_actions,
                    )
                )

                # PPO ratio = new_probability / old_probability.
                # Because we store log probabilities, division becomes subtraction:
                # exp(log_new - log_old).
                # ratio > 1 means the new policy makes this action more likely.
                # ratio < 1 means the new policy makes this action less likely.
                # မြန်မာ: probability_ratio က policy အသစ်က old action ကို အရင်ထက်
                # ပိုဖြစ်စေချင်လား၊ လျော့စေချင်လားကိုပြတယ်။
                probability_ratio = torch.exp(
                    new_log_probabilities - minibatch_old_log_probabilities
                )
                # Normalize advantages inside this minibatch so they have mean 0 and
                # standard deviation 1. This keeps policy-gradient sizes more stable.
                # 1e-8 prevents division by zero if all advantages are identical.
                #
                # .mean() = average of all advantage values in this minibatch.
                # .std()  = how spread out those values are around that average.
                # Sample: minibatch_advantages = tensor([2.0, 4.0, 6.0])
                #   .mean()              = 4.0
                #   .std(unbiased=False) = sqrt(((2-4)^2 + (4-4)^2 + (6-4)^2) / 3)
                #                        = sqrt((4 + 0 + 4) / 3) = sqrt(8/3) ≈ 1.63
                #   normalized           = (advantages - 4.0) / (1.63 + 1e-8)
                #                        ≈ tensor([-1.22, 0.0, 1.22])
                # unbiased=False uses /N (population std), not /(N-1). That matches
                # the usual "normalize this batch" formula in deep learning.
                # မြန်မာ: .mean() က minibatch အတွင်း average။ .std() က average
                # ပတ်လည် ဘယ်လောက်ပြန့်နေလဲ။ normalize လုပ်ရင် mean≈0, std≈1 ဖြစ်တယ်။
                minibatch_advantages = (
                    minibatch_advantages - minibatch_advantages.mean()
                ) / (minibatch_advantages.std(unbiased=False) + 1e-8)

                # What "unclipped" vs "clipped" means:
                #
                #   unclipped = use the real probability ratio as-is
                #               ratio * advantage
                #
                #   clipped   = first force the ratio into a narrow band around 1,
                #               then multiply by advantage
                #               clamp(ratio, 1-ε, 1+ε) * advantage
                #
                # "Clip" means cut off extremes. If the new policy made an action
                # much more/less likely than the old one (ratio far from 1), pretend
                # the change was smaller so one update cannot rewrite the policy.
                #
                # With CLIP_EPSILON = 0.2, clamp range is [0.8, 1.2]:
                #   | ratio | unclipped uses | clipped uses |
                #   |-------|----------------|--------------|
                #   | 1.80  | 1.80           | 1.20         |
                #   | 1.10  | 1.10           | 1.10         |
                #   | 0.50  | 0.50           | 0.80         |
                #
                # မြန်မာ: unclipped = ratio အစစ်အမှန်သုံး။ clipped = ratio ကို
                # 1 အနီးက range ထဲဖြတ်ပြီးမှသုံး။ အရမ်းပြောင်းတာကိုကန့်သတ်တာ။
                #
                # unclipped_policy_objective = probability_ratio * advantage
                # This is the raw "how much should we push this action?" score.
                # - probability_ratio = π_new / π_old
                # - advantage > 0: good action -> want ratio higher (do it more)
                # - advantage < 0: bad action  -> want ratio lower  (do it less)
                #
                # Sample: advantage = +1.0 -> ratio 1.5 -> unclipped = 1.5
                # Sample: advantage = -1.0 -> ratio 1.5 -> unclipped = -1.5
                unclipped_policy_objective: torch.Tensor = (
                    probability_ratio * minibatch_advantages
                )
                # clipped_policy_objective = clamp(ratio, 1-ε, 1+ε) * advantage
                #
                # Same idea as unclipped, but ratio is limited near 1.
                # torch.clamp(value, min, max) keeps value inside [min, max].
                #
                # Sample with advantage = +1.0, CLIP_EPSILON = 0.2:
                #   | ratio | unclipped (= ratio*adv) | clipped (= clamp(ratio)*adv) |
                #   |-------|-------------------------|------------------------------|
                #   | 0.50  | 0.50                    | 0.80                         |
                #   | 1.10  | 1.10                    | 1.10                         |
                #   | 1.80  | 1.80                    | 1.20                         |
                clipped_policy_objective: torch.Tensor = (
                    torch.clamp(
                        probability_ratio,
                        1.0 - CLIP_EPSILON,
                        1.0 + CLIP_EPSILON,
                    )
                    * minibatch_advantages
                )
                # PPO takes the more conservative (smaller) of the two objectives,
                # then negates it because Adam minimizes loss.
                #
                # Sample with advantage = +1.0:
                #   ratio 1.80 -> min(1.80, 1.20) = 1.20 -> actor_loss uses -1.20
                #   ratio 1.10 -> min(1.10, 1.10) = 1.10 -> actor_loss uses -1.10
                #   ratio 0.50 -> min(0.50, 0.80) = 0.50 -> actor_loss uses -0.50
                #
                # torch.minimum picks the smaller value per sample.
                # .mean() turns the minibatch into one scalar loss for backward().
                # မြန်မာ: objective နှစ်ခုထဲက ပိုသေးတာယူပြီး negative လုပ်မှ
                # PyTorch minimize path နဲ့ actor က သင်နိုင်တယ်။
                actor_loss: torch.Tensor = -torch.minimum(
                    unclipped_policy_objective,
                    clipped_policy_objective,
                ).mean()

                # Critic loss trains V(s). If new_values are far from minibatch_returns,
                # the squared error is large. VALUE_COEFFICIENT controls how strongly
                # this critic error affects total_loss.
                # မြန်မာ: critic_loss က V(s) prediction ကို return target နားရောက်အောင်သင်တာ။
                # prediction နဲ့ target ဝေးလေလေ squared error ကြီးလေလေ။
                critic_loss: torch.Tensor = (
                    VALUE_COEFFICIENT * (minibatch_returns - new_values).pow(2).mean()
                )
                # Entropy measures policy randomness. Higher entropy means the
                # Gaussian policy is still exploring.
                # မြန်မာ: entropy က policy ဘယ်လောက် random/exploring ဖြစ်နေလဲတိုင်းတာတာ။
                entropy_bonus = entropy.mean()

                # Total PPO loss:
                # - actor_loss improves action probabilities
                # - critic_loss improves value predictions
                # - entropy bonus is subtracted because more entropy is good for
                #   exploration, while the optimizer minimizes total_loss
                # မြန်မာ: total_loss ထဲမှာ actor loss, critic loss, entropy bonus
                # ပါတယ်။ entropy က exploration ကောင်းစေတဲ့အတွက် loss ထဲကနုတ်ထားတယ်။
                total_loss = (
                    actor_loss + critic_loss - ENTROPY_COEFFICIENT * entropy_bonus
                )

                # Clear gradients from the previous minibatch before backprop.
                # PyTorch does not automatically erase old gradients after
                # optimizer.step(). Gradients accumulate/add together by default.
                # If we skip zero_grad(), this minibatch's gradients would be added
                # on top of the previous minibatch's gradients, causing an incorrect
                # oversized update.
                #
                # So the order is:
                # 1. zero_grad(): clear old gradients
                # 2. backward(): calculate fresh gradients for this minibatch
                # 3. step(): update weights using those fresh gradients
                #
                # မြန်မာ: PyTorch မှာ gradient တွေက အလိုအလျောက်မရှင်းဘူး။ အရင်
                # minibatch ရဲ့ gradient ပေါ်ကို အသစ်ထပ်ပေါင်းသွားနိုင်တယ်။ ဒါကြောင့်
                # backward() မခေါ်ခင် zero_grad() နဲ့ gradient အဟောင်းတွေကိုရှင်းရတယ်။
                # မြန်မာ: minibatch အဟောင်းက gradient တွေကိုရှင်းတယ်။
                self.optimizer.zero_grad()
                # Compute gradients of total_loss with respect to network weights.
                # မြန်မာ: total_loss ကနေ network weights အပေါ် gradient တွက်တယ်။
                total_loss.backward()
                # Clip gradient norm to avoid huge unstable weight updates.
                # မြန်မာ: gradient အရမ်းကြီးသွားရင် training မတည်ငြိမ်နိုင်လို့ clip လုပ်တယ်။
                # nn.utils.clip_grad_norm_(parameters, MAX_GRAD_NORM) checks the
                # combined size/norm of all gradients in the network. If that total
                # gradient is larger than MAX_GRAD_NORM, PyTorch scales the
                # gradients down so the optimizer step is not too large.
                #
                # The trailing underscore in clip_grad_norm_ means this function
                # changes the gradients in-place.
                #
                # မြန်မာ: network gradient အားလုံးရဲ့ စုစုပေါင်းအရွယ်အစားက
                # MAX_GRAD_NORM ထက်ကြီးရင် PyTorch က gradient တွေကို လျှော့ပေးတယ်။
                # ဒါကြောင့် optimizer step အရမ်းကြီးမသွားဘူး။ နောက်ဆုံး underscore
                # (_) က gradients တွေကို in-place ပြောင်းတယ်လို့ဆိုလိုတာ။
                #
                # MAX_GRAD_NORM is the largest allowed combined gradient norm. In
                # config.py it is 0.5, so gradients bigger than 0.5 are scaled down
                # before optimizer.step() changes the weights.
                # မြန်မာ: MAX_GRAD_NORM က gradient စုစုပေါင်းအရွယ်အစားအများဆုံး
                # ခွင့်ပြုချက်။ config.py မှာ 0.5 ဖြစ်တယ်။
                nn.utils.clip_grad_norm_(self.network.parameters(), MAX_GRAD_NORM)
                # Apply the Adam optimizer step to update network weights.
                # မြန်မာ: Adam optimizer က gradient ကိုသုံးပြီး network weights တွေကို update လုပ်တယ်။
                self.optimizer.step()

    def run(self) -> ActorCriticNetwork:
        self.environment.reset(
            pole_angle=self.sample_start_angle(
                self.tracking.get_completed_control_steps()
            )
        )
        observation: ObservationValue = self.environment.get_observation()
        print(
            f"cart-pole PPO force±{self.environment.force_limit:.0f}N "
            f"control={CONTROL_TIMESTEP:.3f}s "
            f"steps={self.total_timesteps} device={self.device}"
        )

        while self.tracking.get_completed_control_steps() < self.total_timesteps:
            self.buffer_store.clear()

            for _ in range(ROLLOUT_STEPS):
                observation_as_tensor = observation.to_tensor(self.device)

                with torch.no_grad():
                    (
                        squashed_action,
                        raw_action,
                        log_probability,
                        entropy,
                        critic_value,
                    ) = self.network.predict_action_and_critic_value(
                        observation_as_tensor
                    )

                force_command: float = self.environment.apply_action(
                    to_numpy_action(squashed_action)
                )
                next_observation: ObservationValue = self.environment.get_observation()
                reward, _ = self.environment.calculate_score_of_given_observation(
                    next_observation,
                    force_command,
                )
                terminated: bool = self.environment.is_terminated(next_observation)
                truncated: bool = self.environment.is_truncated()
                episode_finished: bool = terminated or truncated

                if terminated:
                    next_critic_value: float = 0.0
                else:
                    next_observation_as_tensor: torch.Tensor = (
                        next_observation.to_tensor(self.device)
                    )
                    with torch.no_grad():
                        next_critic_value = float(
                            self.network.predict_critic_value(
                                next_observation_as_tensor
                            ).item()
                        )

                self.buffer_store.append(
                    observation=np.asarray(observation, dtype=np.float32),
                    raw_action=raw_action.cpu().numpy()[0],
                    log_probability=float(log_probability.item()),
                    reward=reward,
                    terminated=terminated,
                    critic_value=float(critic_value.item()),
                    next_critic_value=next_critic_value,
                )

                observation = next_observation
                self.tracking.add_step_reward(reward)
                self.tracking.set_completed_control_steps(
                    self.tracking.get_completed_control_steps() + 1
                )

                if episode_finished:
                    episode_reward = self.tracking.get_current_episode_reward()
                    average_recent_reward = self.tracking.finish_episode()
                    print(
                        f"step={self.tracking.get_completed_control_steps()} "
                        f"episode_reward={episode_reward:.2f} "
                        f"average_reward={average_recent_reward:.2f}"
                    )
                    self.environment.reset(
                        pole_angle=self.sample_start_angle(
                            self.tracking.get_completed_control_steps()
                        )
                    )
                    observation = self.environment.get_observation()

                if self.tracking.get_completed_control_steps() >= self.total_timesteps:
                    break

            batches: RolloutBatches = self.buffer_store.to_batches(self.device)
            advantage_batch, return_batch = self.calculate_gae(batches)
            self.ppo_update(batches, advantage_batch, return_batch)
            self.tracking.mark_ppo_update()

            print(
                "ppo_update_completed "
                f"total_steps={self.tracking.get_completed_control_steps()}"
            )

            if self.tracking.should_evaluate(
                EVALUATION_INTERVAL,
                self.total_timesteps,
            ):
                evaluation_score = self.evaluate_from_downward()
                print(
                    f"evaluation_from_downward "
                    f"total_steps={self.tracking.get_completed_control_steps()} "
                    f"score={evaluation_score:.3f}"
                )
                if self.tracking.update_best_if_improved(
                    evaluation_score,
                    self.network.state_dict(),
                ):
                    self.checkpoint.save(self.network)
                    print(
                        f"best_policy_updated "
                        f"total_steps={self.tracking.get_completed_control_steps()} "
                        f"evaluation_score={self.tracking.get_best_evaluation_score():.3f} "
                        f"path={self.checkpoint.checkpoint_path}"
                    )

        self.network.load_state_dict(self.tracking.get_best_network_weights())
        self.checkpoint.save(self.network)
        print(
            f"best_policy_restored "
            f"evaluation_score={self.tracking.get_best_evaluation_score():.3f}"
        )
        print(
            "checkpoint_saved "
            f"total_steps={self.tracking.get_completed_control_steps()} "
            f"path={self.checkpoint.checkpoint_path}"
        )
        self.environment.close()
        self.evaluation_environment.close()
        return self.network


### Explanation
#
# Big picture:
#   collect data (no learning) -> score with GAE -> learn with PPO update
#
# During the rollout loop there is NO backward() and NO weight update.
# torch.no_grad() is used. The network only predicts actions/values so we can
# store experience. Learning happens later inside Train.ppo_update().
#
# Rollout + PPO update flow:
#
# 1. Get the current observation.
#    This observation is the current state from the environment.
#
# 2. Pass the observation into predict_action_and_critic_value under torch.no_grad().
#    Prediction only. No backward(). Unpacked as:
#    - squashed_action: tanh-squashed action, used by MuJoCo.
#    - raw_action: Gaussian sample, saved for PPO re-scoring.
#    - log_probability: becomes the "old" log probability.
#    - entropy: ignored during rollout collection.
#    - critic_value: V(s_t) for the CURRENT state.
#
# 3. Apply the action with the split environment calls:
#      force_command = environment.apply_action(...)   # MuJoCo physics only
#      next_observation = environment.get_observation()
#      reward, _ = environment.score_transition(...)
#      terminated = environment.is_terminated(next_observation)
#      truncated = environment.is_truncated()
#
# 4. If the episode did not truly terminate, estimate V(s_{t+1}).
#    This is the SECOND value prediction, for a different state (next_state),
#    not a duplicate of step 2. Also under torch.no_grad().
#    Call network.predict_critic_value(s_{t+1}) for critic V only — do NOT call
#    predict_action_and_critic_value here (that would sample an unused next action).
#    After a true termination, next_critic_value = 0 instead of calling the net.
#
#    Why predict value twice?
#      V(s_t)     = predict_action_and_critic_value -> critic_value_batch
#      V(s_{t+1}) = predict_critic_value            -> next_critic_value_batch
#    GAE needs both for:
#      δ = reward + γ · V(s_{t+1}) − V(s_t)
#
# 5. Store rollout data into buffers (still no learning):
#    observation, raw_action, old log probability, reward, termination flag,
#    V(s_t), and V(s_{t+1}) / next_critic_value.
#
# 6. Move the loop forward:
#    observation = next_observation
#
# 7. Repeat steps 1-6 until ROLLOUT_STEPS samples are collected
#    (usually 2048). Network weights are still unchanged.
#
# 8. Convert the Python buffers into Torch tensor batches.
#
# 9. Calculate GAE from the stored rewards/values.
#    GAE returns:
#    - advantage_batch: actor learning signal.
#    - return_batch: critic target.
#
# 10. Run PPO update (this is where learning happens):
#     - re-forward minibatch observations + old raw_actions through the network
#     - get new_log_probabilities, entropy, new_values
#     - compute actor/critic/entropy losses
#     - call backward() and optimizer.step()
#     - actor and critic weights finally change
#
# 11. Repeat:
#     collect rollout -> calculate GAE -> PPO update
#     until total_timesteps is reached.
#
# မြန်မာ:
# အဓိက flow က:
#   data စု (weight မပြောင်း) -> GAE တွက် -> PPO update (ဒီအချိန်မှ learn)
#
# Rollout loop ထဲမှာ backward() မရှိဘူး။ torch.no_grad() သုံးပြီး network က
# action/value ခန့်မှန်းပေးရုံ၊ buffer ထဲသိမ်းရုံပဲ။ Weight မပြောင်းသေးဘူး။
#
# observation ယူ -> no_grad နဲ့ action + V(s_t) တွက် ->
# apply_action / get_observation / score_transition /
# is_terminated / is_truncated ->
# V(s_{t+1}) ခန့်မှန်း (သို့ terminate ဆို 0) -> buffer သိမ်း ->
# next_observation ကို observation လုပ် ->
# 2048 ပြည့်ရင် tensor batch ပြောင်း -> GAE တွက်
# (δ = reward + γ·V(s_{t+1}) − V(s_t)) ->
# Train.ppo_update ထဲမှာ network ပြန်ခေါ်၊ loss တွက်၊ backward()/step() လုပ်။
#
# Value နှစ်ခါခန့်မှန်းရတာက state နှစ်ခုမို့: လက်ရှိ V(s_t) နဲ့
# နောက် state V(s_{t+1})။ တူညီတဲ့ prediction နှစ်ခါမဟုတ်ဘူး။
