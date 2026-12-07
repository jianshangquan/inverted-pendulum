from __future__ import annotations

import torch
from torch import nn
from torch.distributions import Normal

from config import ACTION_SIZE, HIDDEN_SIZE, INITIAL_LOG_STD, OBSERVATION_SIZE


class ActorCriticNetwork(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        # မြန်မာ: shared network က actor နဲ့ critic နှစ်ခုလုံးအတွက် common
        # feature တွေကို observation ကနေထုတ်ပေးတဲ့ layer အစုဖြစ်တယ်။
        self.shared = nn.Sequential(
            nn.Linear(OBSERVATION_SIZE, HIDDEN_SIZE),
            nn.Tanh(),
            nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE),
            nn.Tanh(),
        )
        # မြန်မာ: actor_mean က action Gaussian distribution ရဲ့ mean ကိုခန့်မှန်းတယ်။
        self.actor_mean = nn.Linear(HIDDEN_SIZE, ACTION_SIZE)
        # Learn log(std), not std directly. std must stay positive, but a raw
        # learned std parameter could become zero or negative. exp(log_std)
        # always gives a valid positive std while still letting training adjust it.
        # မြန်မာ: std ကိုတိုက်ရိုက်မသင်ဘဲ log(std) ကိုသင်တယ်။ exp(log_std) လုပ်ရင်
        # std က အမြဲ positive ဖြစ်နေတယ်။
        self.actor_log_std = nn.Parameter(torch.full((ACTION_SIZE,), INITIAL_LOG_STD))
        # မြန်မာ: critic က state တစ်ခုကနေ အနာဂတ် reward ဘယ်လောက်မျှော်လင့်နိုင်လဲ V(s)
        # ကိုခန့်မှန်းတယ်။
        self.critic = nn.Linear(HIDDEN_SIZE, 1)

    def forward(self, observation: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # မြန်မာ: observation ကို shared layers ထဲဖြတ်ပြီး feature တွေထုတ်တယ်။
        shared_features = self.shared(observation)
        # မြန်မာ: actor head က action mean ထုတ်တယ်။
        action_mean = self.actor_mean(shared_features)
        # critic_value is V(s): the critic's estimate of how much discounted
        # future reward this state is worth (not which action to take).
        # Shape: (batch_size, 1). Later squeezed to (batch_size,) for GAE/PPO.
        # မြန်မာ: critic_value က V(s) — ဒီ state ကနေ အနာဂတ် reward ဘယ်လောက်
        # မျှော်လင့်နိုင်လဲဆိုတဲ့ ခန့်မှန်းချက်။ action ရွေးတာ မဟုတ်ဘူး။
        critic_value = self.critic(shared_features)
        return action_mean, critic_value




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
    # မြန်မာ: ဒီ function က PPO actor ရဲ့ action ရွေးတဲ့ mechanism ဖြစ်တယ်။
    # observation ယူ၊ Gaussian mean/std တည်ဆောက်၊ action sample လုပ်၊ tanh နဲ့
    # [-1, 1] ထဲကပ်၊ log probability နဲ့ entropy တွက်ပြီး PPO အတွက်ပြန်ပေးတယ်။
    def predict_action_and_critic_value(
        self,
        observation: torch.Tensor,
        raw_action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample or re-score an action and return PPO training values.

        Args:
            observation: Batch of current environment observations.
                Example shape: (batch_size, OBSERVATION_SIZE), such as (1, 5)
                during rollout or (64, 5) during PPO minibatch update.
            raw_action: Optional unsquashed Gaussian action. When None, sample a
                new raw action for rollout. When provided, re-score that old raw
                action during PPO update without sampling a new one.

        Returns:
            squashed_action: Action after tanh, inside [-1, 1], used by MuJoCo.
            raw_action: Unsquashed Gaussian action, saved for PPO re-scoring.
            log_probability: Log probability of the squashed action.
            entropy: Policy randomness score, used for exploration bonus.
            critic_value: Critic estimate V(s) for each observation.

        မြန်မာ:
            observation က environment state batch ဖြစ်တယ်။
            raw_action မပေးရင် action အသစ် sample လုပ်တယ်။
            raw_action ပေးထားရင် PPO update အတွက် old action ကို probability
            ပြန်တွက်တယ်။
        """
        # Sample:
        # observation = tensor([[0.01, 0.02, 0.10, 0.99, -0.03]])
        # action_mean = tensor([[0.20]])        # actor's preferred raw push
        # critic_value = tensor([[12.40]])      # critic's V(s) estimate
        # မြန်မာ: forward() ကိုခေါ်ပြီး actor ရဲ့ mean action နဲ့ critic ရဲ့ V(s)
        # ခန့်မှန်းချက်ကိုရယူတယ်။
        action_mean, critic_value = self(observation)
        # Convert the learned log standard deviation into the actual standard
        # deviation used by the Gaussian. This std is shared across states, then
        # expanded to match the action_mean batch shape.
        # Sample:
        # self.actor_log_std = Parameter containing tensor([-0.50])
        # torch.exp(-0.50) = 0.61
        # action_standard_deviation = tensor([[0.61]])
        # မြန်မာ: log_std ကို exp လုပ်ပြီး တကယ်သုံးမယ့် standard deviation ရတယ်။
        # std က Gaussian noise ဘယ်လောက်ကျယ်လဲကိုထိန်းတယ်။
        action_standard_deviation: torch.Tensor = torch.exp(self.actor_log_std).expand_as(action_mean)
        # Build a Normal (Gaussian) policy around the predicted mean force.
        # Most samples land near action_mean; action_standard_deviation sets how wide the noise is.
        # Normal(...) does not return one action yet. It returns a distribution
        # object that knows:
        # - mean/location: action_mean, example tensor([[0.20]])
        # - std/spread: action_standard_deviation, example tensor([[0.60]])
        #
        # Sample distribution:
        # Normal(mean=0.20, std=0.60)
        #
        # From this object we can later call:
        # - rsample() to draw a raw action, example tensor([[0.37]])
        # - log_prob(raw_action) to score that raw action
        # - entropy() to measure how random/wide the distribution is
        # မြန်မာ: Normal(...) က action တန်ဖိုးတစ်ခုမထုတ်သေးဘူး။ mean/std သိတဲ့
        # distribution object တစ်ခုတည်ဆောက်တာ။ နောက်မှ rsample(), log_prob(),
        # entropy() တွေခေါ်လို့ရတယ်။
        # Explicit type annotation helps the editor understand this variable.
        # Without it, PyTorch's distribution typing may be reported as Any.
        action_distribution: Normal = Normal(action_mean, action_standard_deviation)

        if raw_action is None:
            # rsample() draws a random action from the Normal distribution.
            # Unlike sample(), it uses the reparameterization trick so gradients
            # can still flow through the sampled action during learning.
            # If raw_action is already given, we are re-scoring an old action in PPO.
            # မြန်မာ: raw_action မရှိသေးရင် Normal distribution ကနေ action အသစ်
            # sample လုပ်တယ်။ rsample() က gradient flow ဖြစ်အောင်ကူညီတယ်။
            # Sample:
            # raw_action = tensor([[0.37]])
            # It is near action_mean=0.20, but random because std=0.61.
            raw_action = action_distribution.rsample()
        # Sample during PPO update:
        # raw_action might already be tensor([[0.37]]) from rollout, so we reuse
        # it instead of sampling a new one.
        # မြန်မာ: PPO update တုန်းမှာ raw_action ကို rollout ကနေပြီးသားပေးလာနိုင်တယ်။
        # အဲဒီအခါ action အသစ်မ sample လုပ်ဘဲ old action ကိုပြန် score လုပ်တယ်။

        # Squash the unbounded Gaussian sample into (-1, 1) for the cart force command.
        # MuJoCo expects an action in that range; tanh keeps every sample inside it.
        # Sample:
        # raw_action = tensor([[0.37]])
        # squashed_action = tanh(0.37) = tensor([[0.35]])
        # မြန်မာ: raw_action က အကန့်အသတ်မရှိနိုင်လို့ tanh နဲ့ [-1, 1] ထဲပြောင်းတယ်။
        # MuJoCo force command က ဒီ range ထဲမှာလိုတယ်။
        squashed_action: torch.Tensor = torch.tanh(raw_action)
        # log_prob(raw_action) returns log(P(raw_action | current policy)).
        # In plain words: score how likely this push was under the current Normal.
        # Bigger (less negative) means more likely. PPO later compares new vs old scores.
        # The log is what training actually needs: the probability ratio
        # π_new / π_old becomes exp(log_new - log_old), a subtraction instead of a
        # division. Raw Gaussian densities are tiny and underflow when multiplied
        # across action dims; logs stay in a usable range and turn that product into a sum.
        # မြန်မာ: log_prob က current policy အရ ဒီ raw_action ဖြစ်နိုင်ခြေကို
        # log scale နဲ့တွက်တာ။ PPO က old log prob နဲ့ new log prob ကိုနှိုင်းယှဉ်တယ်။
        # Sample before tanh correction:
        # log_probability = tensor([[-0.45]])
        # Shape is (batch_size, ACTION_SIZE), for example (1, 1).
        log_probability: torch.Tensor = action_distribution.log_prob(raw_action)
        # tanh changes the probability of the action, so correct the log_prob.
        # Without this, PPO would score the unbounded raw_action, not the (-1, 1) force.
        # a = tanh(u), and da/du = 1 - a^2, so
        # log P(a) = log P(u) - log(1 - a^2). This line is that second term.
        # Near a = 0, tanh is almost linear (1 - a^2 ≈ 1, log ≈ 0), so the
        # correction is tiny. Near ±1, tanh flattens and packs a wide range of u
        # into a thin slice of a, which raises P(a); log(1 - a^2) is largely
        # negative, and subtracting it increases the score.
        # 1e-6 keeps the log argument off zero when squashed_action is near ±1.
        # မြန်မာ: tanh က action ကိုပြောင်းလဲလိုက်တာကြောင့် probability ကိုလည်း
        # correct လုပ်ရတယ်။ 1e-6 က log(0) မဖြစ်အောင်ကာကွယ်တာ။
        # Sample:
        # squashed_action = tensor([[0.35]])
        # tanh_correction = log(1 - 0.35^2 + 1e-6) = tensor([[-0.13]])
        tanh_correction: torch.Tensor = torch.log(1.0 - squashed_action.pow(2) + 1e-6)
        # Apply the tanh correction, then sum over action dims into one score per sample.
        # Sample after tanh correction:
        # corrected per-dim score = -0.45 - (-0.13) = -0.32
        # log_probability = tensor([-0.32])
        # Shape becomes (batch_size,), for example (1,).
        # မြန်မာ: tanh correction ကိုနုတ်ပြီး action dimension တွေကို sum လုပ်တယ်။
        # ဒီ cart-pole မှာ action dimension 1 ခုပဲရှိလို့ sample တစ်ခုကို score တစ်ခုရတယ်။
        log_probability: torch.Tensor = (log_probability - tanh_correction).sum(dim=-1)
        # Entropy measures how random the policy still is. PPO adds a small bonus for this
        # so the agent keeps exploring instead of collapsing to one fixed push.
        # action_distribution.entropy() returns one entropy value per action
        # dimension. Example shape before sum: (batch_size, ACTION_SIZE), such
        # as tensor([[0.91]]) for one observation and one action dimension.
        #
        # Higher entropy means the Gaussian is wider/more random. Lower entropy
        # means the Gaussian is narrower/more certain.
        #
        # .sum(dim=-1) combines all action dimensions into one entropy value per
        # sample. In this cart-pole, ACTION_SIZE is 1, so the sum keeps shape
        # (batch_size,), example tensor([0.91]).
        # မြန်မာ: entropy က policy ဘယ်လောက် random ဖြစ်သေးလဲတိုင်းတာတာ။ entropy
        # ကြီးရင် exploration ပိုများတယ်၊ entropy နည်းရင် action ပိုသေချာ/ကျဉ်းတယ်။
        # Sample:
        # action_distribution.entropy() = tensor([[0.91]])
        # entropy = tensor([0.91])
        entropy: torch.Tensor = action_distribution.entropy().sum(dim=-1)

        # Sample return:
        # squashed_action = tensor([[0.35]])  # sent to environment
        # raw_action = tensor([[0.37]])       # saved for PPO
        # log_probability = tensor([-0.32])   # old/new action likelihood score
        # entropy = tensor([0.91])            # randomness bonus signal
        # critic_value.squeeze(-1) = tensor([12.40])
        # မြန်မာ: return ထဲမှာ environment ကိုပို့မယ့် action, PPO update အတွက်
        # raw_action/log_probability/entropy, critic value estimate တွေပါဝင်တယ်။
        return (
            squashed_action,
            raw_action,
            log_probability,
            entropy,
            critic_value.squeeze(-1),
        )

    def predict_critic_value(self, observation: torch.Tensor) -> torch.Tensor:
        """Return only the critic estimate V(s).

        Use this for GAE bootstrap of V(s_{t+1}), when you do not need an
        action sample. Prefer this over predict_action_and_value() here so we do
        not build a Normal / sample / compute log_prob for an unused action.

        မြန်မာ: critic ရဲ့ V(s) ပဲပြန်ပေးတယ်။ bootstrap အတွက်သုံးတယ်။
        action sample မလိုရင် predict_action_and_value မခေါ်ဘူး။
        """
        _, critic_value = self(observation)
        return critic_value.squeeze(-1)

    def act_deterministic(self, observation: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # မြန်မာ: evaluation/playback အတွက် random sample မလုပ်ဘဲ actor mean ကို
        # တိုက်ရိုက် action အဖြစ်သုံးတယ်။
        action_mean, critic_value = self(observation)
        # မြန်မာ: mean action ကို tanh နဲ့ [-1, 1] ထဲကပ်တယ်။
        squashed_action = torch.tanh(action_mean)
        # မြန်မာ: deterministic action နဲ့ critic value ကိုပြန်ပေးတယ်။
        return squashed_action, critic_value.squeeze(-1)
