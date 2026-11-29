"""အတူတူ သင်တဲ့ ကွန်ရက်ငယ်နှစ်ခု။
Two small networks that learn together.

actor က လှည်းနဲ့ တိုင်ကို ကြည့်ပြီး ဘယ်လောက်တွန်းမလဲ ရွေးတယ်။
The actor looks at the cart and the pole, then chooses how hard to push.

critic က ပုံတစ်ပုံတည်းကို ကြည့်ပြီး နောက်ထပ် ဆုဘယ်လောက် ရဦးမလဲ ခန့်မှန်းတယ်။
The critic looks at the same picture and guesses how much reward is still coming.

နှစ်ခုကို ခွဲထားတယ်။ ခန့်မှန်းဆု အရမ်းကြီးရင် တွန်းချက်ရွေးတာကို မဖျက်အောင်။
They are separate so a huge score guess cannot drown out the choice of push.
"""

from __future__ import annotations

import torch
from torch import nn

from config import (
    HIDDEN_LAYER_SIZE,
    INITIAL_LOG_STANDARD_DEVIATION,
    LOG_STANDARD_DEVIATION_MAXIMUM,
    LOG_STANDARD_DEVIATION_MINIMUM,
)


class ActorCritic(nn.Module):
    """သရုပ်ဆောင်နဲ့ တန်ဖိုးကွန်ရက်ကို ခွဲထားတယ်။ တန်ဖိုးအကြီးက မူဝါဒကို မဖျက်အောင်။
    Separate actor and critic so the value scale does not drown the policy.
    """

    # လှည်းအား ပျမ်းမျှကို ထုတ်တဲ့ ကွန်ရက်။
    # Network that outputs the mean cart-force command.
    actor: nn.Sequential
    # အခြေအနေတစ်ခု ဘယ်လောက်တန်တယ်လဲ ခန့်မှန်းတဲ့ ကွန်ရက်။
    # Network that estimates how good the current state is.
    critic: nn.Sequential
    # အားကျပန်းပမာဏရဲ့ log။ လေ့ကျင့်စဉ် ရှာဖွေမှုကို ထိန်းတယ်။
    # Log of the action noise. It sets how widely training explores.
    log_standard_deviation: nn.Parameter

    def __init__(self, observation_size: int, action_size: int) -> None:
        """အလွှာ ၁၂၈-၁၂၈ နှစ်ခု ဆောက်တယ်။ အားထွက်ပေါက်ကို ၀ က စတယ်။
        Build two 128-128 networks. The force output starts at zero.
        """
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(observation_size, HIDDEN_LAYER_SIZE),
            nn.ELU(),
            nn.Linear(HIDDEN_LAYER_SIZE, HIDDEN_LAYER_SIZE),
            nn.ELU(),
            nn.Linear(HIDDEN_LAYER_SIZE, action_size),
        )
        self.critic = nn.Sequential(
            nn.Linear(observation_size, HIDDEN_LAYER_SIZE),
            nn.ELU(),
            nn.Linear(HIDDEN_LAYER_SIZE, HIDDEN_LAYER_SIZE),
            nn.ELU(),
            nn.Linear(HIDDEN_LAYER_SIZE, 1),
        )
        # အစအားက ၀။ လေ့ကျင့်မှုက လိုအပ်မှ အားကို တည်ဆောက်တယ်။
        # The first force is zero. Training builds a force only when the reward asks for one.
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)
        self.log_standard_deviation = nn.Parameter(torch.full((action_size,), INITIAL_LOG_STANDARD_DEVIATION))

    def forward(self, observation: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """အားပျမ်းမျှနဲ့ အခြေအနေတန်ဖိုးကို ပြန်ပေးတယ်။
        Return the mean force and the state value.
        """
        return self.actor(observation), self.critic(observation).squeeze(-1)

    def _dist(self, action_mean: torch.Tensor) -> torch.distributions.Normal:
        """အားပျမ်းမျှပတ်လည် ပုံမှန်ဖြန့်ကျက်မှု။ ကျပန်းပမာဏကို အကန့်အသတ်ထဲ ညှပ်ထားတယ်။
        Normal distribution around the mean force. The noise stays inside its limits.
        """
        standard_deviation = self.log_standard_deviation.clamp(
            LOG_STANDARD_DEVIATION_MINIMUM,
            LOG_STANDARD_DEVIATION_MAXIMUM,
        ).exp()
        return torch.distributions.Normal(action_mean, standard_deviation)

    def evaluate(
        self,
        observation: torch.Tensor,
        action: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """လုပ်ဆောင်ချက်တစ်ခုရဲ့ ဖြစ်နိုင်ခြေ၊ ကျပန်းပမာဏ၊ တန်ဖိုးကို ပြန်တွက်တယ်။
        Recompute an action's log probability, entropy, and value for the policy update.
        """
        action_mean, value = self.forward(observation)
        distribution = self._dist(action_mean)
        log_probability = distribution.log_prob(action).sum(-1)
        entropy = distribution.entropy().sum(-1)
        return log_probability, entropy, value
