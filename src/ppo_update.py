from __future__ import annotations

import torch
import torch.nn as nn
import torch.optim as optim

from config import (
    CLIP_EPSILON,
    ENTROPY_COEFFICIENT,
    MAX_GRAD_NORM,
    MINIBATCH_SIZE,
    UPDATE_EPOCHS,
    VALUE_COEFFICIENT,
)
from network import ActorCritic


### PPO Update Explanation
#
# ppo_update() is the learning part after rollout collection.
#
# Rollout collection in train.py saves old data:
# - observations
# - raw actions sampled by the old policy
# - old log probabilities
# - GAE advantages
# - critic return targets
#
# This function then updates the network:
#
# 1. Shuffle all rollout sample indexes.
# 2. Split the rollout into minibatches.
# 3. Re-score the old raw actions using the current/new policy.
# 4. Compare new log probability with old log probability.
# 5. Build the PPO probability ratio:
#    ratio = exp(new_log_probability - old_log_probability)
# 6. Use advantage to decide whether the action should become more likely or
#    less likely.
# 7. Clip the ratio so the actor cannot change too much in one update.
# 8. Train the critic with return_batch.
# 9. Add entropy bonus so the policy keeps exploring.
# 10. Backpropagate total_loss and let Adam update network weights.
#
# မြန်မာ PPO update ရှင်းပြချက်:
#
# ppo_update() က rollout data စုပြီးနောက် network ကိုတကယ် update လုပ်တဲ့အပိုင်းပါ။
#
# train.py က rollout အတွင်းမှာ old data တွေကိုသိမ်းထားတယ်:
# - observations
# - old policy က sample လုပ်ခဲ့တဲ့ raw actions
# - old log probabilities
# - GAE advantages
# - critic return targets
#
# ဒီ function က အောက်ပါအဆင့်တွေနဲ့ network ကို update လုပ်တယ်:
#
# 1. rollout sample index တွေကို random order အဖြစ် shuffle လုပ်တယ်။
# 2. rollout batch ကို minibatch အသေးတွေခွဲတယ်။
# 3. old raw actions တွေကို current/new policy နဲ့ probability ပြန်တွက်တယ်။
# 4. new log probability နဲ့ old log probability ကိုနှိုင်းယှဉ်တယ်။
# 5. PPO probability ratio ကိုတွက်တယ်:
#    ratio = exp(new_log_probability - old_log_probability)
# 6. advantage ကိုသုံးပြီး action ကို ပိုဖြစ်စေချင်လား၊ လျော့စေချင်လားဆုံးဖြတ်တယ်။
# 7. ratio ကို clip လုပ်ပြီး actor/policy ကို update တစ်ခါမှာ အရမ်းမပြောင်းအောင်ထိန်းတယ်။
# 8. return_batch ကိုသုံးပြီး critic ကို train လုပ်တယ်။
# 9. entropy bonus ထည့်ပြီး policy ကို explore ဆက်လုပ်စေတယ်။
# 10. total_loss ကို backpropagate လုပ်ပြီး Adam optimizer က network weights တွေကိုပြောင်းတယ်။


def ppo_update(
    # Actor-critic network being trained. The actor chooses actions; the critic
    # predicts state values.
    # မြန်မာ: train လုပ်မယ့် actor-critic network ဖြစ်တယ်။ actor က action
    # ရွေးပြီး critic က state value ကိုခန့်မှန်းတယ်။
    network: ActorCritic,
    # Optimizer that will change network weights after gradients are computed.
    # မြန်မာ: gradient တွက်ပြီးနောက် network weight တွေကိုပြောင်းပေးမယ့် optimizer။
    optimizer: optim.Optimizer,
    # Batch of states collected during rollout. Example shape: (2048, 5).
    # မြန်မာ: rollout တုန်းကစုထားတဲ့ state/observation batch။ ဥပမာ shape (2048, 5)။
    observation_batch: torch.Tensor,
    # Batch of unsquashed Gaussian actions sampled during rollout.
    # Example shape: (2048, 1).
    # မြန်မာ: rollout တုန်းက Gaussian distribution က sample လုပ်ထားတဲ့ raw actions။
    raw_action_batch: torch.Tensor,
    # Log probabilities from the old policy, saved during rollout. PPO compares
    # these with new log probabilities after the network changes.
    # မြန်မာ: old policy နဲ့ action တွေရဲ့ log probability။ PPO က new probability
    # နဲ့နှိုင်းယှဉ်ဖို့သိမ်းထားတာ။
    old_log_probability_batch: torch.Tensor,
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
    total_sample_count = len(observation_batch)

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
        shuffled_sample_order = torch.randperm(total_sample_count, device=observation_batch.device)

        # Walk through the shuffled indices in chunks of MINIBATCH_SIZE.
        # Example with MINIBATCH_SIZE=64: indices 0:64, 64:128, ...
        # မြန်မာ: shuffled indexes တွေကို MINIBATCH_SIZE အရွယ် အပိုင်းသေးတွေခွဲပြီးသုံးတယ်။
        for minibatch_start in range(0, total_sample_count, MINIBATCH_SIZE):
            # Pick the index numbers for this minibatch.
            # မြန်မာ: ဒီ minibatch အတွက်သုံးမယ့် sample index တွေကိုရွေးတယ်။
            minibatch_indices = shuffled_sample_order[minibatch_start : minibatch_start + MINIBATCH_SIZE]

            # Gather the states for this minibatch.
            # မြန်မာ: ဒီ minibatch ထဲမှာပါတဲ့ observation/state တွေကိုယူတယ်။
            minibatch_observations = observation_batch[minibatch_indices]
            # Gather the exact raw actions sampled during rollout.
            # မြန်မာ: rollout တုန်းက sample လုပ်ထားတဲ့ exact raw actions တွေကိုယူတယ်။
            minibatch_raw_actions = raw_action_batch[minibatch_indices]
            # Gather the old log probabilities for those same actions.
            # မြန်မာ: အဲဒီ action တွေရဲ့ old log probabilities တွေကိုယူတယ်။
            minibatch_old_log_probabilities = old_log_probability_batch[minibatch_indices]
            # Gather the GAE advantages for actor learning.
            # မြန်မာ: actor update အတွက် GAE advantages တွေကိုယူတယ်။
            minibatch_advantages = advantage_batch[minibatch_indices]
            # Gather the return targets for critic learning.
            # မြန်မာ: critic update အတွက် return targets တွေကိုယူတယ်။
            minibatch_returns = return_batch[minibatch_indices]

            # Re-score the old raw actions using the current network. Passing
            # minibatch_raw_actions tells get_action_and_value() not to sample a
            # new action, but to calculate how likely the old action is now.
            # We ignore the returned action and raw_action with underscores
            # because PPO only needs new_log_probabilities, entropy, and values.
            # မြန်မာ: old raw actions တွေကို current policy နဲ့ probability
            # ပြန်တွက်တယ်။ action အသစ် sample မလုပ်ဘူး။ PPO update အတွက်
            # new_log_probabilities, entropy, new_values ပဲလိုတယ်။
            _, _, new_log_probabilities, entropy, new_values = network.get_action_and_value(
                minibatch_observations,
                minibatch_raw_actions,
            )

            # PPO ratio = new_probability / old_probability.
            # Because we store log probabilities, division becomes subtraction:
            # exp(log_new - log_old).
            # ratio > 1 means the new policy makes this action more likely.
            # ratio < 1 means the new policy makes this action less likely.
            # မြန်မာ: probability_ratio က policy အသစ်က old action ကို အရင်ထက်
            # ပိုဖြစ်စေချင်လား၊ လျော့စေချင်လားကိုပြတယ်။
            probability_ratio = torch.exp(new_log_probabilities - minibatch_old_log_probabilities)
            # Normalize advantages inside this minibatch so they have mean 0 and
            # standard deviation 1. This keeps policy-gradient sizes more stable.
            # 1e-8 prevents division by zero if all advantages are identical.
            # မြန်မာ: advantage တွေကို mean 0, standard deviation 1 ဖြစ်အောင်
            # normalize လုပ်တယ်။ ဒီလိုလုပ်တာက gradient size ကိုပိုတည်ငြိမ်စေတယ်။
            minibatch_advantages = (minibatch_advantages - minibatch_advantages.mean()) / (
                minibatch_advantages.std(unbiased=False) + 1e-8
            )

            # Unclipped objective: if advantage is positive, increase this
            # action's probability; if negative, decrease it.
            # မြန်မာ: unclipped objective က advantage positive ဆို action
            # probability တိုးချင်တယ်၊ negative ဆို လျှော့ချင်တယ်။
            unclipped_policy_objective = probability_ratio * minibatch_advantages
            # Clipped objective: limit the ratio to a small range around 1.
            # This prevents the actor from changing too much in one update.
            #
            # torch.clamp(value, min, max) keeps value inside [min, max].
            # Example with CLIP_EPSILON=0.2:
            # - ratio 0.50 becomes 0.80
            # - ratio 1.10 stays 1.10
            # - ratio 1.80 becomes 1.20
            # In PPO, this says the new policy should not make an old action
            # much less likely or much more likely in a single update.
            # မြန်မာ: clipped objective က ratio ကို 1 နားက range သေးသေးထဲကပ်ထားတယ်။
            # ဒါကြောင့် update တစ်ခါမှာ policy အရမ်းမပြောင်းဘူး။
            # torch.clamp(...) is the PyTorch tensor version of NumPy's
            # np.clip(...). Both mean "limit this value to a min/max range."
            # We use clamp here because probability_ratio is a Torch tensor.
            clipped_policy_objective = (
                torch.clamp(probability_ratio, 1.0 - CLIP_EPSILON, 1.0 + CLIP_EPSILON)
                * minibatch_advantages
            )
            # PPO uses the smaller objective to be conservative. PyTorch
            # optimizers minimize losses, so the actor objective is negated.
            # မြန်မာ: PPO က conservative ဖြစ်ဖို့ objective နှစ်ခုထဲက ပိုသေးတာကိုသုံးတယ်။
            # PyTorch optimizer က minimize လုပ်တာဖြစ်လို့ actor objective ကို negative ပြောင်းတယ်။
            # torch.minimum(a, b) compares two tensors element by element and
            # keeps the smaller value for each sample. PPO uses the smaller of
            # unclipped and clipped objectives so the policy update stays
            # conservative.
            # .mean() averages all samples in the minibatch into one scalar loss
            # number, because backprop needs one final loss value to optimize.
            # မြန်မာ: torch.minimum က sample တစ်ခုချင်းအတွက် objective နှစ်ခုထဲက
            # ပိုသေးတာကိုရွေးတယ်။ .mean() က minibatch တစ်ခုလုံးကို average လုပ်ပြီး
            # scalar loss တစ်ခုထုတ်ပေးတယ်။
            actor_loss = -torch.minimum(unclipped_policy_objective, clipped_policy_objective).mean()

            # Critic loss trains V(s). If new_values are far from minibatch_returns,
            # the squared error is large. VALUE_COEFFICIENT controls how strongly
            # this critic error affects total_loss.
            # မြန်မာ: critic_loss က V(s) prediction ကို return target နားရောက်အောင်သင်တာ။
            # prediction နဲ့ target ဝေးလေလေ squared error ကြီးလေလေ။
            critic_loss = VALUE_COEFFICIENT * (minibatch_returns - new_values).pow(2).mean()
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
            total_loss = actor_loss + critic_loss - ENTROPY_COEFFICIENT * entropy_bonus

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
            optimizer.zero_grad()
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
            nn.utils.clip_grad_norm_(network.parameters(), MAX_GRAD_NORM)
            # Apply the Adam optimizer step to update network weights.
            # မြန်မာ: Adam optimizer က gradient ကိုသုံးပြီး network weights တွေကို update လုပ်တယ်။
            optimizer.step()
