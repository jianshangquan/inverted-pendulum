"""လှည်းကို တိုင်အပေါ်တင်ပြီး ကိုင်ထားအောင် သင်တဲ့ ဖိုင်။
This file teaches the cart to swing the pole up and hold it there.

အပေါ်ကနေ အောက်ကို ဖတ်ပါ။
Read this file from top to bottom.

1. schedule_name နဲ့ sample_start က အပိုင်းတစ်ခု ဘယ်မှာ စမလဲ ရွေးတယ်။
   schedule_name and sample_start choose where one practice episode begins.
   အရင် တိုင်က အပေါ်နားက စတယ်။ လှည်းက ကိုင်တတ်အောင်။
   First the pole starts nearly upright, so the cart learns to hold it.
   ပြီးမှ စထောင့် ကျယ်လာတယ်။ နောက်ဆုံး အပိုင်းတိုင်း အောက်က စတယ်။
   Then the start leans farther, until every episode starts hanging down.

2. train() က အဆင့် ၁,၀၀၀,၀၀၀ မပြည့်မချင်း ဒီလေးချက်ကို ထပ်လုပ်တယ်။
   train() repeats these four steps until 1,000,000 control steps are done.
   - စက္ကန့် ၈၀ ခန့် ကစားပြီး ဖြစ်သမျှကို ချရေးတယ်။
     Play for about 80 seconds and write down what happened.
   - တွန်းချက်တိုင်းကို အမှတ်ပေးတယ်။ တိုင် နှေးပြီး မတ်တတ် ဖြစ်အောင် ကူညီသလား။
     Score each push. Did it help the pole end up slow and upright?
   - ကွန်ရက်ကို နည်းနည်းပဲ ပြင်တယ်။ ကူညီတဲ့ တွန်းချက်က နောက်တစ်ခါ ပိုဖြစ်အောင်။
     Change the network a little, so a helpful push becomes more likely.
   - ၁၀ ကြိမ်ပြင်တိုင်း သိမ်းပြီး စမ်းတယ်။ စမ်းသပ်အမှတ် အကောင်းဆုံးကို မှတ်ထားတယ်။
     Every 10 changes, save the file and test it. Remember the best test.

ကွန်ရက်မြင်တဲ့ ဂဏန်းငါးခုက လှည်းတည်နေရာ၊ လှည်းအမြန်နှုန်း၊
တိုင်ထောင့်ရဲ့ sin၊ cos၊ တိုင်လည်နှုန်း။
The five numbers the network sees are cart position, cart speed,
sin of the pole angle, cos of the pole angle, and how fast the pole spins.

ထောင့် ၀ က မတ်တတ်။ လှည်းအားက -၁ ကနေ ၁။
Angle 0 is upright. The cart force is a number from -1 to 1.

    python3 src/main.py
    mjpython src/main.py --watch
    python3 src/main.py --check

Mac မှာ ပြတင်းကို mjpython နဲ့ပဲ ဖွင့်လို့ရတယ်။
On a Mac the window only opens with mjpython.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import TypedDict

import numpy as np
import torch
from torch import nn

from config import (
    ADVANTAGE_EPSILON,
    BALANCE_ANGLE_SPREAD,
    BALANCE_POLE_RATE_SPREAD,
    BALANCE_STEPS,
    CLIP_RANGE,
    CONTROL_TIMESTEP,
    DISCOUNT,
    ENTROPY_COEFFICIENT,
    EVALUATION_HANG_SECONDS,
    EVALUATION_LEAN_ANGLE,
    EVALUATION_LEAN_SECONDS,
    EVALUATION_TAIL_SECONDS,
    GAE_LAMBDA,
    GRADIENT_CLIP,
    HANG_SCORE_WEIGHT,
    HANGING_ANGLE_NOISE,
    HANGING_POLE_RATE_SPREAD,
    HOLD_PRACTICE_PROBABILITY,
    INITIAL_OBSERVATION_COUNT,
    LEAN_SCORE_WEIGHT,
    LEARNING_RATE,
    LOG_STANDARD_DEVIATION_MAXIMUM,
    LOG_STANDARD_DEVIATION_MINIMUM,
    MINIBATCH_SIZE,
    OPTIMIZATION_EPOCHS,
    PREVIEW_INTERVAL,
    RECENT_EPISODE_COUNT,
    RESUME_OBSERVATION_COUNT,
    ROLLOUT_SIZE,
    SAVE_INTERVAL,
    TRAINING_CART_POSITION_SPREAD,
    TRAINING_CART_VELOCITY_SPREAD,
    VALUE_LOSS_COEFFICIENT,
    WIDEN_STEPS,
)
from device import training_device
from env import CartPoleEnv
from play import preview_policy, rollout_policy, upright_fraction
from action import normalize
from checkpoint import load_policy, save_checkpoint
from network import ActorCritic


def _running_stats_update(
    mean: np.ndarray,
    variance: np.ndarray,
    count: float,
    batch: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """အခြေအနေ ပျမ်းမျှနဲ့ ကွဲလွဲမှုကို အသစ်တွေနဲ့ ပေါင်းတယ်။
    Fold a new batch of observations into the running mean and variance.
    """
    batch_mean: np.ndarray = batch.mean(axis=0)
    batch_variance: np.ndarray = batch.var(axis=0)
    batch_count: int = batch.shape[0]
    delta: np.ndarray = batch_mean - mean
    total: float = count + batch_count
    new_mean: np.ndarray = mean + delta * batch_count / total
    existing_sum_of_squares: np.ndarray = variance * count
    batch_sum_of_squares: np.ndarray = batch_variance * batch_count
    combined_sum_of_squares: np.ndarray = existing_sum_of_squares + batch_sum_of_squares + delta**2 * count * batch_count / total
    return new_mean, combined_sum_of_squares / total, total


def schedule_name(completed_steps: int) -> str:
    """အခု အဆင့်အမည်။ အပေါ်နား၊ ကျယ်နေ၊ ဒါမှမဟုတ် အောက်က စ။
    Name of the current phase: near upright, widening, or hanging down.

    အပေါ်က ကိုင်တတ်မှ အောက်က လွှဲတက်တာ သင်လို့ရတယ်။
    The pole only learns to stay up if it practices from near the top first.
    After that, the starting angle widens until every episode begins hanging down.
    """
    if completed_steps < BALANCE_STEPS:
        return "near upright"
    if completed_steps < BALANCE_STEPS + WIDEN_STEPS:
        return "widening"
    return "hanging down"


def sample_start(random_generator: np.random.Generator, completed_steps: int) -> tuple[float, float, np.ndarray]:
    """အပိုင်းတစ်ခုအတွက် တိုင်ထောင့်၊ လှည်းတည်နေရာ၊ အဆစ်နှုန်း။
    Pole angle, cart position, and joint rates for one training episode.

    အစပိုင်းက အပေါ်နားက စတယ်။ အလယ်မှာ တစ်ခါတလေ အပေါ်နား၊ ကျန်တာ ကျယ်လာတယ်။
    နောက်ဆုံးအဆင့်မှာ အပိုင်းတိုင်း အောက်က စတယ်။
    Early episodes start near upright. During widening, some still start there
    while the rest spread toward hanging. After that, every episode starts down.
    """
    practicing_hold: bool = completed_steps < BALANCE_STEPS or (
        completed_steps < BALANCE_STEPS + WIDEN_STEPS and random_generator.random() < HOLD_PRACTICE_PROBABILITY
    )
    pole_angle: float
    pole_rate: float
    if practicing_hold:
        pole_angle = float(random_generator.uniform(-BALANCE_ANGLE_SPREAD, BALANCE_ANGLE_SPREAD))
        pole_rate = float(random_generator.uniform(-BALANCE_POLE_RATE_SPREAD, BALANCE_POLE_RATE_SPREAD))
    elif completed_steps < BALANCE_STEPS + WIDEN_STEPS:
        blend: float = (completed_steps - BALANCE_STEPS) / WIDEN_STEPS
        spread: float = BALANCE_ANGLE_SPREAD + blend * (np.pi - BALANCE_ANGLE_SPREAD)
        pole_angle = float(random_generator.uniform(-spread, spread))
        pole_rate = float(random_generator.uniform(-BALANCE_POLE_RATE_SPREAD, BALANCE_POLE_RATE_SPREAD))
    else:
        pole_angle = float(np.pi + random_generator.uniform(-HANGING_ANGLE_NOISE, HANGING_ANGLE_NOISE))
        pole_rate = float(random_generator.uniform(-HANGING_POLE_RATE_SPREAD, HANGING_POLE_RATE_SPREAD))
    cart_position: float = float(random_generator.uniform(-TRAINING_CART_POSITION_SPREAD, TRAINING_CART_POSITION_SPREAD))
    cart_velocity: float = float(random_generator.uniform(-TRAINING_CART_VELOCITY_SPREAD, TRAINING_CART_VELOCITY_SPREAD))
    joint_velocity: np.ndarray = np.array([cart_velocity, pole_rate], dtype=np.float64)
    return pole_angle, cart_position, joint_velocity


def score_recorded_pushes(
    reward_buffer: np.ndarray,
    value_buffer: np.ndarray,
    next_value_buffer: np.ndarray,
    termination_buffer: np.ndarray,
    discount: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """နောက်ပြန်လျှောက်ပြီး တွန်းချက်တိုင်း ဘယ်လောက်ကူညီလဲ တွက်တယ်။
    Walk backward and score how helpful each push was.

    နောက်က ဆုကောင်းရင် အဲဒီတွန်းချက်က အမှတ်ရတယ်။ ပြီးရင် အမှတ်တွေကို ပျမ်းမျှ ၀ ဖြစ်အောင် ညှိတယ်။
    A later good score gives credit to the push before it. The scores are then centered at 0.
    """
    step_count: int = int(reward_buffer.shape[0])
    helpfulness: np.ndarray = np.zeros(step_count, dtype=np.float32)
    credit_from_later_steps: float = 0.0
    time_index: int
    for time_index in range(step_count - 1, -1, -1):
        better_than_expected = (
            reward_buffer[time_index]
            + discount * next_value_buffer[time_index]
            - value_buffer[time_index]
        )
        future_still_counts = 1.0 - termination_buffer[time_index]
        credit_from_later_steps = better_than_expected + discount * gae_lambda * future_still_counts * credit_from_later_steps
        helpfulness[time_index] = credit_from_later_steps
    target_return: np.ndarray = helpfulness + value_buffer
    centered_helpfulness: np.ndarray = (helpfulness - helpfulness.mean()) / (helpfulness.std() + ADVANTAGE_EPSILON)
    return centered_helpfulness, target_return


def test_from_two_starts(
    environment: CartPoleEnv,
    network: ActorCritic,
    observation_mean: np.ndarray,
    observation_variance: np.ndarray,
) -> tuple[float, float, bool, float]:
    """အောက်က စတာနဲ့ ယိမ်းနေတာ နှစ်ခုလုံး စမ်းတယ်။
    Test a hanging start and a leaning start.

    ပြန်တန်ဖိုးက ယိမ်းကိုင်အမှတ်၊ အောက်ကနေ ကိုင်အမှတ်၊ ပြုတ်ကျသလား၊ နောက်ဆုံးထောင့်။
    Returns the lean-hold score, the from-hanging score, whether it fell, and the final angle.
    """
    hanging_angles: np.ndarray
    hanging_ended: bool
    hanging_angles, _, hanging_ended = rollout_policy(
        environment,
        network,
        observation_mean,
        observation_variance,
        np.pi,
        EVALUATION_HANG_SECONDS,
    )
    lean_angles: np.ndarray
    lean_angles, _, _ = rollout_policy(
        environment,
        network,
        observation_mean,
        observation_variance,
        EVALUATION_LEAN_ANGLE,
        EVALUATION_LEAN_SECONDS,
    )
    from_hanging_score: float = upright_fraction(hanging_angles, EVALUATION_TAIL_SECONDS)
    from_lean_score: float = upright_fraction(lean_angles, EVALUATION_TAIL_SECONDS)
    if hanging_angles.size:
        final_angle_degrees: float = float(np.rad2deg(hanging_angles[-1]))
    else:
        final_angle_degrees = float("nan")
    return from_lean_score, from_hanging_score, hanging_ended, final_angle_degrees


class _Best(TypedDict):
    """အကဲဖြတ်အမှတ် အမြင့်ဆုံး မူဝါဒ။ လေ့ကျင့်မှုအဆုံးမှာ ဒီဟာကို ပြန်သိမ်းတယ်။
    Highest-scoring policy seen in evaluation. Training restores it at the end.
    """

    score: float
    network: dict[str, torch.Tensor]
    observation_mean: np.ndarray
    observation_variance: np.ndarray


def train(steps: int, save_path: Path, seed: int, resume: Path | None) -> None:
    """PPO လေ့ကျင့်မှုတစ်ခုလုံး။ ပြီးရင် မော်ဒယ်ကို သိမ်းတယ်။
    Run one PPO training session and save the checkpoint.
    """
    environment: CartPoleEnv = CartPoleEnv(seed=seed)
    evaluation_environment: CartPoleEnv = CartPoleEnv(seed=seed + 1)
    # torch.manual_seed(seed) fixes PyTorch's random number generator so the same --seed produces the same training run.
    torch.manual_seed(seed)
    device: torch.device = training_device()
    # Create the actor-critic network and its optimizer.
    network: ActorCritic = ActorCritic(environment.observation_size, environment.action_size).to(device)
    optimizer: torch.optim.Adam = torch.optim.Adam(network.parameters(), lr=LEARNING_RATE)

    # observation_mean: [0. 0. 0. 0. 0.]
    observation_mean: np.ndarray = np.zeros(environment.observation_size, dtype=np.float64)
    # observation_variance: [1, 1, 1, 1, 1]
    observation_variance: np.ndarray = np.ones(environment.observation_size, dtype=np.float64)
    observation_count: float = INITIAL_OBSERVATION_COUNT
    # ဆက်လေ့ကျင့်ရင် သိမ်းထားတဲ့ ကွန်ရက်နဲ့ အခြေအနေစာရင်းကို ပြန်ယူတယ်။
    # Resume loads the saved network and its observation statistics.
    if resume is not None:
        saved_network: ActorCritic
        saved_network, observation_mean, observation_variance = load_policy(resume)
        # state_dict က သရုပ်ဆောင်၊ တန်ဖိုးကွန်ရက်၊ log_standard_deviation အလေးချိန်တွေ။ ဖိုင်ထဲ "net" ကနေ လာတယ်။
        # state_dict holds the actor, critic, and log_standard_deviation weights. They were saved under "net".
        network.load_state_dict(saved_network.state_dict())
        observation_count = RESUME_OBSERVATION_COUNT
        network.train()

    # မူဝါဒကို တစ်ခါ ပြင်ခင် ကစားပြီး မှတ်ထားမယ့် ထိန်းချုပ်အဆင့်။ ၄၀၉၆ ဆင့်က ၈၂ စက္ကန့်ခန့်။
    # Control steps played and recorded before one policy update. 4096 steps is about 82 seconds.
    rollout_size: int = ROLLOUT_SIZE
    # နောင်ဆုကို အဆင့်တိုင်း ၀.၉၉၅ နဲ့ လျှော့တယ်။ ၁ နီးလို့ စက္ကန့်အတော်ကြာတဲ့ ကိုင်ထားမှုကို မှတ်မိတယ်။
    # Each later reward is multiplied by 0.995. Near 1, so holding for several seconds still counts.
    discount: float = DISCOUNT
    # အားသာချက်ကို ချက်ချင်းဆုနဲ့ နောက်ထပ်ဆုတွေ ပေါင်းပြီး ခန့်မှန်းတယ်။
    # Mixes the immediate reward with later rewards when estimating how good an action was.
    gae_lambda: float = GAE_LAMBDA
    # စုထားတဲ့ ၄၀၉၆ ဆင့်ကို မူဝါဒတစ်ခါ ပြင်တိုင်း ၄ ကြိမ် ပြန်သုံးတယ်။
    # The collected 4096 steps are reused 4 times for each policy update.
    optimization_epochs: int = OPTIMIZATION_EPOCHS
    # ၄၀၉၆ ဆင့်ကို တစ်ခါ ၂၅၆ ဆင့်စီ ခွဲပြီး အလေးချိန်ကို ပြင်တယ်။
    # Each of those passes updates the weights on 256 steps at a time.
    minibatch_size: int = MINIBATCH_SIZE
    # အားအသစ်က အဟောင်းထက် ၂၀ ရာခိုင်နှုန်းထက် ပိုမပြောင်းအောင် ညှပ်တယ်။
    # Keeps a new action probability within 20 percent of the one that collected the step.
    clip_range: float = CLIP_RANGE
    # ကျပန်းအား ကြီးရင် တိုင် အပေါ်ရောက်တာနဲ့ ပြန်ပြုတ်တယ်။ ဒါကြောင့် ဒီဆုက သေးတယ်။
    # A large entropy bonus keeps the cart force noisy, and a noisy force
    # knocks the pole off the top as soon as it arrives.
    entropy_coefficient: float = ENTROPY_COEFFICIENT

    # ဒီအပြေးမှာ ကုန်သွားတဲ့ ထိန်းချုပ်အဆင့်။ ၀ ကနေ ပြန်ရေတယ်၊ ဆက်လေ့ကျင့်ရင်လည်း သင်ရိုး အစက ပြန်စတယ်။
    # Control steps finished in this run. It starts at 0, so resume also restarts the schedule.
    completed_steps: int = 0
    # အခု သင်ရိုးအမည်။ အပေါ်နား၊ ကျယ်နေ၊ ဒါမှမဟုတ် အောက်က စ။ ပြောင်းမှ ပုံနှိပ်တယ်။
    # Name of the current schedule. Near upright, widening, or hanging down. Printed only when it changes.
    phase: str | None = None

    def begin_episode() -> np.ndarray:
        """အပိုင်းသစ် စပြီး အစအခြေအနေကို ပြန်ပေးတယ်။ အဆင့်ပြောင်းရင် ပုံနှိပ်တယ်။
        Start one episode and return its first observation. Print when the phase changes.
        """
        # phase ကို ဒီအထဲမှာ အသစ်မဆောက်ဘူး။ train ထဲက phase ကို ပြင်တယ်။ မရှိရင် အမည်ကို အပိုင်းတိုင်း ထပ်ပုံနှိပ်မယ်။
        # Do not create a new phase here. Update the phase in train. Without this, the name would print on every episode.
        nonlocal phase
        # ဒီအဆင့်အရေအတွက်အတွက် သင်ရိုးအမည်။ အရင်အမည်နဲ့ မတူမှ ပုံနှိပ်တယ်။
        # Schedule name for the current step count. Printed only when it differs from the last one.
        next_phase: str = schedule_name(completed_steps)
        if next_phase != phase:
            phase = next_phase
            print(f"episodes start {phase}")
        # သင်ရိုးက ရွေးတဲ့ တိုင်ထောင့်၊ လှည်းတည်နေရာ၊ အဆစ်နှုန်း။ explore=False က နောက်ထပ်ဆူညံမှု မထပ်ထည့်ဘူး။
        # Pole angle, cart position, and joint rates chosen by the schedule. explore=False adds no extra noise.
        pole_angle: float
        cart_position: float
        joint_velocity: np.ndarray
        pole_angle, cart_position, joint_velocity = sample_start(environment.random_generator, completed_steps)
        return environment.reset(
            pole_angle=pole_angle,
            cart_position=cart_position,
            joint_velocity=joint_velocity,
            explore=False,
        )

    # ကွန်ရက် အခု မြင်နေတဲ့ အခြေအနေငါးခု။ အပိုင်းသစ်တစ်ခုက စတယ်။
    # The five values the network sees now. The first episode starts here.
    observation: np.ndarray = begin_episode()
    # မပြီးသေးတဲ့ အပိုင်းရဲ့ ဆုစုစုပေါင်းနဲ့ အဆင့်အရေအတွက်။ ပြီးရင် ၀ ပြန်တင်တယ်။
    # Reward total and step count of the episode still running. Both return to 0 when it ends.
    episode_return: float = 0.0
    episode_length: int = 0
    # ပြီးသွားတဲ့ အပိုင်းတွေရဲ့ (ဆု, အရှည်)။ ပုံနှိပ်တဲ့ ပျမ်းမျှက နောက်ဆုံး ၂၀ ခု။
    # Finished episodes as (reward, length). The printed average uses the last 20.
    finished_returns: list[tuple[float, int]] = []
    # PPO ပြင်ဆင်မှု အရေအတွက်။ ၁၀ ကြိမ်တိုင်း သိမ်းတယ်၊ ၅၀ ကြိမ်တိုင်း ပြတင်းပြတယ်။
    # Number of PPO updates. The checkpoint is saved every 10, and the viewer opens every 50.
    update_index: int = 0
    # အကဲဖြတ်အမှတ် အမြင့်ဆုံး မူဝါဒ။ လေ့ကျင့်မှုအဆုံးမှာ နောက်ဆုံးမူဝါဒက ညံ့ရင် ဒီဟာကို ပြန်ထားတယ်။
    # Highest-scoring policy from evaluation. Restored at the end if the last policy scores lower.
    best: _Best | None = None

    print(
        f"cart-pole PPO  observation {environment.observation_size}  force ±{environment.force:.0f} N  "
        f"control {CONTROL_TIMESTEP:.3f} s  steps {steps}  device {device}"
    )

    # အောက်က လေးချက်ကို အဆင့်ပြည့်တဲ့အထိ ထပ်လုပ်တယ်။
    # The four steps below repeat until the step budget is used up.
    while completed_steps < steps:
        rollout_length: int = min(rollout_size, steps - completed_steps)
        raw_observation_buffer: np.ndarray = np.zeros((rollout_length, environment.observation_size), dtype=np.float64)
        normalized_observation_buffer: np.ndarray = np.zeros((rollout_length, environment.observation_size), dtype=np.float32)
        action_buffer: np.ndarray = np.zeros((rollout_length, environment.action_size), dtype=np.float32)
        log_probability_buffer: np.ndarray = np.zeros(rollout_length, dtype=np.float32)
        reward_buffer: np.ndarray = np.zeros(rollout_length, dtype=np.float32)
        value_buffer: np.ndarray = np.zeros(rollout_length, dtype=np.float32)
        next_value_buffer: np.ndarray = np.zeros(rollout_length, dtype=np.float32)
        termination_buffer: np.ndarray = np.zeros(rollout_length, dtype=np.float32)
        height_buffer: np.ndarray = np.zeros(rollout_length, dtype=np.float32)
        held_buffer: np.ndarray = np.zeros(rollout_length, dtype=np.float32)

        # အဆင့် ၁။ ကစားပြီး ချရေးတယ်။ ဘာမြင်လဲ၊ ဘယ်လောက်တွန်းလဲ၊ ဆုဘယ်လောက်ရလဲ။
        # Step 1. Play and write it down: what the cart saw, how hard it pushed, and the score.
        time_index: int
        for time_index in range(rollout_length):
            raw_observation_buffer[time_index] = observation
            scaled_observation: np.ndarray = normalize(observation, observation_mean, observation_variance)
            one_row: torch.Tensor = torch.as_tensor(scaled_observation, device=device).unsqueeze(0)
            with torch.no_grad():
                mean_push: torch.Tensor
                score_guess: torch.Tensor
                mean_push, score_guess = network.forward(one_row)
                possible_pushes: torch.distributions.Normal = network._dist(mean_push)
                sampled_push: torch.Tensor = possible_pushes.sample()
                chance_of_this_push: torch.Tensor = possible_pushes.log_prob(sampled_push).sum(-1)
            raw_action: np.ndarray = sampled_push.squeeze(0).cpu().numpy()
            applied_action: np.ndarray = np.clip(raw_action, -1.0, 1.0)
            next_observation: np.ndarray
            reward: float
            terminated: bool
            truncated: bool
            info: dict[str, float]
            next_observation, reward, terminated, truncated, info = environment.step(applied_action)
            # ပြုတ်ကျရင် နောက်ဆု မရှိတော့ဘူး။ အချိန်ကုန်ရုံဆို နောက်အခြေအနေကို ဆက်ခန့်မှန်းတယ်။
            # A fall has no future reward. A timeout still asks what the next moment is worth.
            next_value: float
            if terminated:
                next_value = 0.0
            else:
                with torch.no_grad():
                    next_scaled_observation: np.ndarray = normalize(next_observation, observation_mean, observation_variance)
                    next_row: torch.Tensor = torch.as_tensor(next_scaled_observation, device=device).unsqueeze(0)
                    next_score_guess: torch.Tensor = network.forward(next_row)[1]
                    next_value = float(next_score_guess.item())

            normalized_observation_buffer[time_index] = scaled_observation
            action_buffer[time_index] = raw_action
            log_probability_buffer[time_index] = float(chance_of_this_push.item())
            reward_buffer[time_index] = reward
            value_buffer[time_index] = float(score_guess.item())
            next_value_buffer[time_index] = next_value
            termination_buffer[time_index] = float(terminated)
            height_buffer[time_index] = info["upright"]
            held_buffer[time_index] = info["held"]

            episode_return += reward
            episode_length += 1
            if terminated or truncated:
                finished_returns.append((episode_return, episode_length))
                episode_return = 0.0
                episode_length = 0
                observation = begin_episode()
            else:
                observation = next_observation

        observation_mean, observation_variance, observation_count = _running_stats_update(
            observation_mean, observation_variance, observation_count, raw_observation_buffer
        )
        # အဆင့် ၂။ တွန်းချက်တိုင်းကို အမှတ်ပေးတယ်။
        # Step 2. Score every push.
        advantages: np.ndarray
        returns: np.ndarray
        advantages, returns = score_recorded_pushes(
            reward_buffer,
            value_buffer,
            next_value_buffer,
            termination_buffer,
            discount,
            gae_lambda,
        )

        # အဆင့် ၃။ ကွန်ရက်ကို နည်းနည်းပဲ ပြင်တယ်။ ကူညီတဲ့ တွန်းချက်ကို ပိုလုပ်အောင်။
        # တစ်ခါတည်း ၂၀ ရာခိုင်နှုန်းထက် ပိုမပြောင်းရ။
        # Step 3. Change the network only a little, so a helpful push becomes more likely.
        # One update may not move a push by more than 20 percent.
        observation_batch: torch.Tensor = torch.as_tensor(normalized_observation_buffer, device=device)
        action_batch: torch.Tensor = torch.as_tensor(action_buffer, device=device)
        old_log_probability: torch.Tensor = torch.as_tensor(log_probability_buffer, device=device)
        advantage_batch: torch.Tensor = torch.as_tensor(advantages, device=device)
        return_batch: torch.Tensor = torch.as_tensor(returns, device=device)
        epoch_index: int
        for epoch_index in range(optimization_epochs):
            shuffled_order: torch.Tensor = torch.randperm(rollout_length)
            minibatch_start: int
            for minibatch_start in range(0, rollout_length, minibatch_size):
                minibatch_index: torch.Tensor = shuffled_order[minibatch_start : minibatch_start + minibatch_size]
                new_log_probability: torch.Tensor
                randomness: torch.Tensor
                score_guess: torch.Tensor
                new_log_probability, randomness, score_guess = network.evaluate(
                    observation_batch[minibatch_index],
                    action_batch[minibatch_index],
                )
                how_much_the_push_changed: torch.Tensor = (new_log_probability - old_log_probability[minibatch_index]).exp()
                full_update: torch.Tensor = how_much_the_push_changed * advantage_batch[minibatch_index]
                smallest_allowed: float = 1.0 - clip_range
                largest_allowed: float = 1.0 + clip_range
                limited_change: torch.Tensor = how_much_the_push_changed.clamp(smallest_allowed, largest_allowed)
                limited_update: torch.Tensor = limited_change * advantage_batch[minibatch_index]
                careful_update: torch.Tensor = torch.min(full_update, limited_update)
                push_loss: torch.Tensor = -careful_update.mean()
                score_error: torch.Tensor = (score_guess - return_batch[minibatch_index]).pow(2).mean()
                score_loss: torch.Tensor = VALUE_LOSS_COEFFICIENT * score_error
                keep_a_little_randomness: torch.Tensor = entropy_coefficient * randomness.mean()
                loss: torch.Tensor = push_loss + score_loss - keep_a_little_randomness
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(network.parameters(), GRADIENT_CLIP)
                optimizer.step()

        completed_steps += rollout_length
        update_index += 1
        if finished_returns:
            recent_episodes: list[tuple[float, int]] = finished_returns[-RECENT_EPISODE_COUNT:]
            mean_return: float = sum(episode_return_value for episode_return_value, _episode_length in recent_episodes) / len(recent_episodes)
            mean_length: float = sum(episode_length_value for _episode_return_value, episode_length_value in recent_episodes) / len(recent_episodes)
        else:
            mean_return = episode_return
            mean_length = float(episode_length)
        action_standard_deviation: float = float(
            network.log_standard_deviation.clamp(
                LOG_STANDARD_DEVIATION_MINIMUM,
                LOG_STANDARD_DEVIATION_MAXIMUM,
            ).exp().mean().item()
        )
        print(
            f"update {update_index:4d}  steps {completed_steps:7d}  "
            f"return {mean_return:7.2f}  length {mean_length:6.1f}  "
            f"height {height_buffer.mean():.2f}  hold {held_buffer.mean():.2f}  "
            f"std {action_standard_deviation:.2f}"
        )

        if update_index % SAVE_INTERVAL == 0:
            save_checkpoint(
                save_path,
                network,
                observation_mean,
                observation_variance,
                environment.observation_size,
                environment.action_size,
            )
            print(f"saved {save_path}")
            # အဆင့် ၄။ အောက်က စတာနဲ့ ယိမ်းနေတာ နှစ်ခုလုံး စမ်းတယ်။
            # Step 4. Test both a hanging start and a lean. A lucky swing cannot replace a cart that can balance.
            lean_score: float
            score: float
            hanging_ended: bool
            final_angle: float
            lean_score, score, hanging_ended, final_angle = test_from_two_starts(
                evaluation_environment,
                network,
                observation_mean,
                observation_variance,
            )
            rank: float = LEAN_SCORE_WEIGHT * lean_score + HANG_SCORE_WEIGHT * score
            print(
                f"eval    update {update_index:4d}  "
                f"hold from lean {lean_score:.2f}  "
                f"from down, last 4s upright {score:.2f}  final {final_angle:+.1f} deg  ended {hanging_ended}"
            )
            if best is None or rank > best["score"]:
                best = {
                    "score": rank,
                    "network": copy.deepcopy(network.state_dict()),
                    "observation_mean": observation_mean.copy(),
                    "observation_variance": observation_variance.copy(),
                }
        if update_index % PREVIEW_INTERVAL == 0:
            preview_policy(network, observation_mean, observation_variance, update_index)

    # နောက်ဆုံးကွန်ရက်က အကောင်းဆုံးအကဲဖြတ်ထက် ညံ့ရင် အကောင်းဆုံးကို ပြန်ထားတယ်။
    # If the last network scores below the best evaluation, restore that best one.
    if best is not None:
        final_lean_score: float
        final_hang_score: float
        final_lean_score, final_hang_score, _, _ = test_from_two_starts(
            evaluation_environment,
            network,
            observation_mean,
            observation_variance,
        )
        final_score: float = LEAN_SCORE_WEIGHT * final_lean_score + HANG_SCORE_WEIGHT * final_hang_score
        if best["score"] > final_score:
            network.load_state_dict(best["network"])
            observation_mean = best["observation_mean"]
            observation_variance = best["observation_variance"]
            print(f"kept best eval {best['score']:.2f} over final {final_score:.2f}")
    save_checkpoint(
        save_path,
        network,
        observation_mean,
        observation_variance,
        environment.observation_size,
        environment.action_size,
    )
    print(f"saved {save_path}")
