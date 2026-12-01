from __future__ import annotations

import copy

import numpy as np
import torch
from torch import optim

from action import to_numpy_action
from checkpoint import save_checkpoint
from config import (
    BALANCE_ANGLE_SPREAD,
    BALANCE_TIMESTEPS,
    CHECKPOINT_PATH,
    CONTROL_TIMESTEP,
    DOWNWARD_ANGLE_NOISE,
    EVALUATION_INTERVAL,
    EVALUATION_UPRIGHT_ANGLE,
    LEARNING_RATE,
    ROLLOUT_STEPS,
    SEED,
    TOTAL_TIMESTEPS,
    WIDEN_TIMESTEPS,
)
from device import training_device as choose_training_device
from env import CartPoleEnv, wrap
from gae import calculate_gae
from network import ActorCritic
from ppo_update import ppo_update


def train(
    total_timesteps: int = TOTAL_TIMESTEPS,
    seed: int = SEED,
    checkpoint_path=CHECKPOINT_PATH,
    initial_network: ActorCritic | None = None,
) -> ActorCritic:
    """Train the PPO actor-critic network.

    မြန်မာ: PPO actor-critic network ကို train လုပ်တဲ့ main function ဖြစ်တယ်။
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
        bootstrap_value = 0.0 after true termination, otherwise V(next_state)

    Sample values after converting rollout buffers into batches:

        observation_batch shape = (2048, 5)
        raw_action_batch shape = (2048, 1)
        old_log_probability_batch shape = (2048,)
        reward_batch shape = (2048,)
        termination_batch shape = (2048,), values like 0.0 or 1.0
        value_batch shape = (2048,)
        next_value_batch shape = (2048,)
        advantage_batch shape = (2048,)
        return_batch shape = (2048,)

    PPO uses the rollout batch to update the network. Evaluation periodically
    checks the deterministic policy from the downward starting position.

    မြန်မာ: rollout batch ဆိုတာ environment ထဲမှာ action အများကြီးစမ်းပြီး
    သိမ်းထားတဲ့ data အစုပါ။ PPO က အဲဒီ batch ကိုသုံးပြီး network weight တွေကို
    update လုပ်တယ်။
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    # မြန်မာ: seed သတ်မှတ်ထားတာက random result တွေကို ထပ် run ရင်ပိုတူအောင်လုပ်တာ။

    selected_device = choose_training_device()
    environment = CartPoleEnv()
    evaluation_environment = CartPoleEnv()
    # မြန်မာ: environment က training အတွက်သုံးတာ၊ evaluation_environment က
    # check/evaluate လုပ်ဖို့ သီးသန့်သုံးတာ။
    network: ActorCritic = (
        initial_network.to(selected_device)
        if initial_network is not None
        else ActorCritic().to(selected_device)
    )
    network.train()  # switch to training mode
    optimizer: optim.Optimizer = optim.Adam(network.parameters(), lr=LEARNING_RATE)
    # မြန်မာ: optimizer က loss ကနေ gradient တွက်ပြီး network weight တွေပြောင်းပေးတာ။

    completed_control_steps = 0
    # TRACKING: total reward inside the current episode. This is only for
    # terminal logging, not for PPO math.
    # မြန်မာ: ဒီ variable က terminal မှာ reward ပြဖို့ပဲသုံးတယ်။ PPO formula ထဲမဝင်ဘူး။
    current_episode_reward = 0.0
    # TRACKING: recent episode rewards for terminal average logging.
    # မြန်မာ: ပြီးသွားတဲ့ episode reward တွေကို သိမ်းပြီး average reward ပြဖို့သုံးတယ်။
    finished_episode_rewards: list[float] = []
    best_evaluation_score = float("-inf")
    best_network_weights = copy.deepcopy(network.state_dict())
    completed_ppo_updates = 0
    # မြန်မာ: best_* တွေက အကောင်းဆုံး policy ကိုနောက်ဆုံးပြန် restore လုပ်ဖို့သိမ်းတာ။

    def sample_start_angle(completed_steps: int) -> float:
        # Choose the next episode's starting pole angle based on how far
        # training has progressed. completed_steps is needed because the task
        # difficulty changes over time: easy first, then medium, then hard.
        # မြန်မာ: training ဘယ်လောက်ပြီးပြီလဲဆိုတဲ့ completed_steps ကိုကြည့်ပြီး
        # episode စမယ့် pole angle ကိုရွေးတယ်။ အစမှာလွယ်၊ နောက်ပိုင်းခက်အောင်
        # curriculum learning လုပ်တာ။
        if completed_steps < BALANCE_TIMESTEPS:
            # Stage 1: start close to upright. This is the easiest task, so the
            # model can first learn simple balancing instead of full swing-up.
            # မြန်မာ: Stage 1 မှာ pole ကို မတ်တတ်နားကစတယ်။ အရင်ဆုံး balance
            # ထိန်းတာကို သင်စေချင်လို့။
            return float(np.random.uniform(-BALANCE_ANGLE_SPREAD, BALANCE_ANGLE_SPREAD))
        if completed_steps < BALANCE_TIMESTEPS + WIDEN_TIMESTEPS:
            # Stage 2: slowly widen the possible start angle. At the start of
            # this stage, widening_progress is near 0; at the end, it is near 1.
            # မြန်မာ: Stage 2 မှာ စမယ့် angle range ကိုတဖြည်းဖြည်းကျယ်စေတယ်။
            # widening_progress က 0 နားကနေ 1 နားအထိတက်သွားတယ်။
            widening_progress = (completed_steps - BALANCE_TIMESTEPS) / WIDEN_TIMESTEPS
            # Move from a small angle range toward pi radians. pi means the pole
            # can start almost anywhere, including near hanging downward.
            # မြန်မာ: angle_spread က သေးတဲ့ range ကနေ pi radians နားအထိကျယ်လာတယ်။
            angle_spread = BALANCE_ANGLE_SPREAD + widening_progress * (np.pi - BALANCE_ANGLE_SPREAD)
            # Pick a random angle inside the current allowed range, for example
            # between -0.5 and +0.5 early, then wider later.
            # မြန်မာ: လက်ရှိခွင့်ပြုထားတဲ့ angle range ထဲက random angle တစ်ခုရွေးတယ်။
            return float(np.random.uniform(-angle_spread, angle_spread))
        # Stage 3: start near downward, the hardest real swing-up problem.
        # Downward is pi radians because upright is 0, and a little noise keeps
        # the policy from memorizing one exact starting angle.
        # မြန်မာ: Stage 3 မှာ pole ကို အောက်ကနေစတယ်။ ဒါက full swing-up task
        # ဖြစ်ပြီး အခက်ဆုံးအဆင့်ပါ။
        return float(np.pi + np.random.uniform(-DOWNWARD_ANGLE_NOISE, DOWNWARD_ANGLE_NOISE))

    def evaluate_from_downward(evaluation_episode_count: int = 3) -> float:
        # Evaluate the current policy from the hardest start: pole hanging down.
        # This function does not train or update weights. It only returns a
        # score telling us how often the pole stayed near upright.
        # Sample score: 0.0 means never upright, 1.0 means upright for the whole
        # final evaluation window.
        # မြန်မာ: ဒီ function က train မလုပ်ဘူး။ လက်ရှိ policy ကို အောက်ကနေစပြီး
        # ဘယ်လောက်ကောင်းကောင်းမတ်တတ်ထိန်းနိုင်လဲ score တစ်ခုတွက်ပေးတာ။
        # Remember whether the network was in train mode so we can restore it.
        was_in_training_mode = network.training
        # Switch to eval mode for checking, not training. This tells PyTorch to
        # use evaluation behavior for layers that behave differently during
        # train vs test, such as Dropout or BatchNorm. This network mostly uses
        # Linear/Tanh layers, but eval mode is still the correct habit.
        # မြန်မာ: evaluation လုပ်တဲ့အခါ network ကို eval mode ပြောင်းတယ်။
        # weight update မလုပ်ဘဲ စမ်းကြည့်တာပဲ။
        network.eval()
        # One score per evaluation episode. Each score is in [0.0, 1.0].
        evaluation_scores: list[float] = []
        try:
            # Run several independent downward-start episodes and average them.
            # မြန်မာ: episode အများကြီးစမ်းပြီး average score ယူတာက result ကို
            # episode တစ်ခုတည်းထက် ပိုတည်ငြိမ်စေတယ်။
            for _ in range(evaluation_episode_count):
                # pi radians is hanging downward because upright is 0.
                # မြန်မာ: upright က 0 radians ဖြစ်လို့ pi radians က အောက်ကိုတွဲကျနေတဲ့ angle။
                evaluation_environment.reset(pole_angle=np.pi)
                observation = evaluation_environment.get_observation()
                # Store 1.0 for each step where the pole is near upright, else 0.0.
                # မြန်မာ: pole မတ်တတ်နားရှိတဲ့ step ကို 1.0 သိမ်းပြီး မရှိရင် 0.0 သိမ်းတယ်။
                upright_history: list[float] = []
                for _ in range(evaluation_environment.max_episode_steps):
                    # Convert the current ObservationValue into a batch-1 tensor.
                    # မြန်မာ: ObservationValue ကို network ထဲထည့်လို့ရတဲ့ tensor အဖြစ်ပြောင်းတယ်။
                    observation_as_tensor = observation.to_tensor(selected_device)
                    with torch.no_grad():
                        # Deterministic action uses the actor mean, not random
                        # Gaussian sampling. Evaluation should measure the
                        # learned behavior, not exploration noise.
                        # မြန်မာ: evaluation မှာ random action မသုံးဘဲ mean action ကိုသုံးတယ်။
                        # ဒါကြောင့် policy တကယ်သင်ထားတာကိုတိုင်းတာနိုင်တယ်။
                        action, _ = network.act_deterministic(observation_as_tensor)
                    # Run the chosen action in the separate evaluation environment.
                    # မြန်မာ: ရွေးထားတဲ့ action ကို evaluation environment ထဲမှာ run တယ်။
                    observation, _, terminated, truncated, _ = evaluation_environment.step(
                        to_numpy_action(action)
                    )
                    # Ask the environment for the raw pole angle, then wrap it
                    # to [-pi, pi] before checking if it is near upright.
                    # မြန်မာ: pole angle ကို [-pi, pi] ထဲပြန်ထည့်ပြီး upright နားရှိ/မရှိစစ်တယ်။
                    pole_angle = wrap(evaluation_environment.get_raw_pole_angle())
                    # Save whether this step counts as upright for evaluation.
                    upright_history.append(float(abs(pole_angle) < EVALUATION_UPRIGHT_ANGLE))
                    if terminated or truncated:
                        break
                # Score only the final 200 steps. This rewards policies that
                # not only swing up, but also keep holding near upright.
                # မြန်မာ: နောက်ဆုံး 200 steps ကိုပဲ score ယူတာက swing up လုပ်နိုင်ရုံမက
                # မတ်တတ်ဆက်ထိန်းနိုင်လားကိုတိုင်းတာဖို့ပါ။
                final_window = upright_history[-200:]
                evaluation_scores.append(float(np.mean(final_window)) if final_window else 0.0)
        finally:
            # Always restore the previous train/eval mode, even if evaluation
            # exits early or raises an error.
            # မြန်မာ: evaluation ပြီးရင် မူလ train/eval mode ကိုပြန်ထားတယ်။
            network.train(was_in_training_mode)
        # Return the average upright-holding score across evaluation episodes.
        # မြန်မာ: evaluation episode အားလုံးရဲ့ average score ကိုပြန်ပေးတယ်။
        return float(np.mean(evaluation_scores))

    environment.reset(pole_angle=sample_start_angle(completed_control_steps))
    observation = environment.get_observation()
    # မြန်မာ: training environment ကို curriculum start angle နဲ့စပြီး ပထမ
    # observation ကိုယူထားတယ်။
    print(
        f"cart-pole PPO force±{environment.force_limit:.0f}N "
        f"control={CONTROL_TIMESTEP:.3f}s "
        f"steps={total_timesteps} device={selected_device}"
    )

    # A rollout is one collection phase before learning.
    #
    # In this PPO code, the current policy runs in the environment for
    # ROLLOUT_STEPS control steps. During those steps we save observations,
    # actions, log probabilities, rewards, done flags, and critic values. After
    # the rollout is collected, PPO uses that whole batch to update the network.
    #
    # မြန်မာ: rollout ဆိုတာ learning/update မလုပ်ခင် environment ထဲမှာ current
    # policy နဲ့ step အများကြီး run ပြီး data စုတဲ့အဆင့်ပါ။ Data စုပြီးမှ PPO
    # က အဲဒီ batch တစ်ခုလုံးကိုသုံးပြီး network ကို update လုပ်တယ်။
    while completed_control_steps < total_timesteps:
        # မြန်မာ: PPO update တစ်ခါလုပ်ဖို့ rollout data တွေကို ဒီ list တွေထဲမှာ
        # စုထားမယ်။ rollout ပြီးမှ tensor batch အဖြစ်ပြောင်းမယ်။
        observation_buffer: list[np.ndarray] = []
        raw_action_buffer: list[np.ndarray] = []
        log_probability_buffer: list[float] = []
        reward_buffer: list[float] = []
        termination_buffer: list[float] = []
        value_buffer: list[float] = []
        next_value_buffer: list[float] = []

        # This inner loop is the rollout. Example: if ROLLOUT_STEPS = 2048, the
        # policy acts 2048 times, then PPO learns from those 2048 saved samples.
        # မြန်မာ: ဒီ loop က rollout ဖြစ်တယ်။ ဥပမာ ROLLOUT_STEPS = 2048 ဆိုရင်
        # action 2048 ကြိမ်လုပ်ပြီးမှ PPO update တစ်ခါလုပ်မယ်။
        for _ in range(ROLLOUT_STEPS): # 2048 loop
            # Convert the current NumPy observation from the environment into a
            # batch-1 Torch tensor on the selected training device. The network
            # expects a batch dimension, so one state becomes shape (1, features).
            # This is the current state s_t. The actor uses it to choose the
            # action, and the critic uses it to estimate V(s_t).
            # Sample: observation shape (5,) -> observation_as_tensor shape (1, 5).
            # မြန်မာ: လက်ရှိ state/observation ကို network ထဲထည့်ဖို့ tensor
            # အဖြစ်ပြောင်းတယ်။ batch dimension ကြောင့် shape က (1, 5) ဖြစ်တယ်။
            observation_as_tensor = observation.to_tensor(selected_device)

            # We are collecting experience here, not updating weights yet.
            # no_grad() avoids building a large computation graph for every
            # environment step, which saves memory and keeps rollout collection fast.
            # မြန်မာ: ဒီအပိုင်းမှာ experience စုတာပဲလုပ်တယ်။ weight update
            # မလုပ်သေးတဲ့အတွက် gradient မလိုဘူး။
            with torch.no_grad():
                # Ask the actor-critic to predict action + critic value:
                # - predicted_action: tanh-squashed action in [-1, 1], for MuJoCo.
                # - predicted_raw_action: unsquashed Gaussian sample, saved so
                #   PPO can re-score the exact same sample during the update.
                # - predicted_log_probability: how likely predicted_raw_action
                #   was under this policy (becomes the "old" log probability).
                # - predicted_critic_value: VALUE PREDICTION #1 = V(s_t).
                # The underscore ignores entropy during rollout.
                # Sample:
                # predicted_action=[[0.35]],
                # predicted_raw_action=[[0.37]],
                # predicted_log_probability=[-0.82],
                # predicted_critic_value=[12.4]   # V(s_t)
                # မြန်မာ: predict_action_and_value က action + V(s_t) ခန့်မှန်းတယ်။
                (
                    predicted_action,
                    predicted_raw_action,
                    predicted_log_probability,
                    _,
                    predicted_critic_value,
                ) = network.predict_action_and_value(observation_as_tensor)

            # Split stages:
            # 1) apply_action: force + MuJoCo physics
            # 2) get_observation: next state after physics
            # 3) score_transition: reward only
            # 4) is_terminated / is_truncated: done flags separately
            #
            # to_numpy_action() moves the tensor to CPU, detaches it, and removes
            # the batch dim: predicted_action shape (1, 1) -> array([0.35]).
            # Sample:
            # predicted_force_command=0.35
            # next_observation ~ cart/pole state after 20 ms
            # reward=1.72, terminated=False, truncated=False
            # မြန်မာ: physics / observation / reward / done flags ကို သီးခြားခွဲခေါ်တယ်။
            predicted_action_numpy = to_numpy_action(predicted_action)
            predicted_force_command = environment.apply_action(predicted_action_numpy)
            next_observation = environment.get_observation()
            reward, _ = environment.calculate_score_of_given_observation(
                next_observation,
                predicted_force_command,
            )
            terminated = environment.is_terminated(next_observation)
            truncated = environment.is_truncated()
            # Gym-style environments split endings into two cases:
            # - terminated: the task ended naturally, for example the cart fell
            #   outside the rail or the caught pole fell too far.
            # - truncated: the episode hit the maximum length.
            # Either one means this episode is over and should be reset.
            # မြန်မာ: terminated ဖြစ်ရင် task ပျက်လို့ပြီးတာ။ truncated ဖြစ်ရင်
            # time limit ပြည့်လို့ပြီးတာ။ နှစ်ခုထဲကတစ်ခုဖြစ်ရင် episode အသစ်စမယ်။
            episode_finished: bool = terminated or truncated

            if terminated:
                # If the episode truly terminated, there is no future state to
                # learn value from. Future credit stops here, so bootstrap with 0.
                # bootstrap_value means "the critic's estimate of future reward
                # from the next state." After true termination, there is no useful
                # next state, so that future value is exactly 0.
                # မြန်မာ: တကယ် terminate ဖြစ်သွားရင် နောက် state ကနေ future reward
                # မရှိတော့လို့ bootstrap_value ကို 0 ထားတယ်။
                bootstrap_value = 0.0
            else:
                # VALUE PREDICTION #2 = V(s_{t+1}) for the NEXT state.
                # Different state from prediction #1, not a duplicate.
                # GAE needs both:
                #   δ = reward + γ · V(s_{t+1}) − V(s_t)
                # Actor does not choose an action here; critic only.
                # Sample: next_observation shape (5,) ->
                # next_observation_as_tensor shape (1, 5).
                # မြန်မာ: ဒါက value prediction ဒုတိယအကြိမ်။ next state
                # V(s_{t+1})။ V(s_t) နဲ့ မတူဘူး။ GAE က နှစ်ခုလုံးလိုတယ်။
                next_observation_as_tensor = next_observation.to_tensor(selected_device)
                # We only need a prediction, not a training update, so do not
                # record gradients for this forward pass.
                with torch.no_grad():
                    # Critic-only: predict_critic_value() returns V(s_{t+1}).
                    # Do NOT call predict_action_and_value() here — that would also
                    # sample an unused next action / log_prob / entropy.
                    # The next action is chosen on the next loop iteration when
                    # observation = next_observation.
                    # Sample: predicted_next_critic_value = tensor([12.1])
                    # မြန်မာ: V(s_{t+1}) ပဲလိုလို့ predict_critic_value() ခေါ်တယ်။
                    # predict_action_and_value မခေါ်ဘူး (action sample မလိုသေးလို့)။
                    predicted_next_critic_value = network.predict_critic_value(
                        next_observation_as_tensor
                    )
                # predicted_next_critic_value is a one-element tensor. item()
                # extracts that scalar for the rollout buffer.
                # မြန်မာ: tensor ထဲက scalar တန်ဖိုးကို Python float အဖြစ်ထုတ်ပြီး
                # buffer ထဲသိမ်းတယ်။
                bootstrap_value = float(predicted_next_critic_value.item())

            # Save the state before the action. PPO trains on (state, action,
            # reward, next_value) tuples collected by the old policy.
            # မြန်မာ: action မလုပ်ခင် state ကိုသိမ်းတယ်။ PPO က နောက်ပိုင်းဒီ data
            # တွေနဲ့ train လုပ်မယ်။
            observation_buffer.append(np.asarray(observation, dtype=np.float32))
            # Save the raw Gaussian action, not the tanh-squashed action. The
            # policy distribution lives in raw-action space, and the tanh
            # correction in network.py handles the squashed force probability.
            # မြန်မာ: PPO probability တွက်ဖို့ tanh မလုပ်ခင် raw_action ကိုသိမ်းတယ်။
            raw_action_buffer.append(predicted_raw_action.cpu().numpy()[0])
            # Save the old log probability before the policy changes. During the
            # update, PPO computes exp(new_log_prob - old_log_prob).
            # မြန်မာ: policy မပြောင်းခင် action probability score ကိုသိမ်းထားတာ။
            log_probability_buffer.append(float(predicted_log_probability.item()))
            # Save the immediate reward from this one environment step.
            # မြန်မာ: ဒီ step တစ်ခုရဲ့ reward ကိုသိမ်းတယ်။
            reward_buffer.append(reward)
            # Save 1.0 for true termination and 0.0 otherwise. GAE uses this to
            # cut future credit across real failures, but not across timeouts.
            # မြန်မာ: termination ဖြစ်ရင် 1.0 သိမ်းပြီး မဖြစ်ရင် 0.0 သိမ်းတယ်။
            # GAE က future credit ဖြတ်ဖို့ ဒီ flag ကိုသုံးတယ်။
            termination_buffer.append(float(terminated))
            # Save the critic's estimate for the current state, V(s).
            # မြန်မာ: critic က လက်ရှိ state အတွက်ခန့်မှန်းထားတဲ့ V(s) ကိုသိမ်းတယ်။
            value_buffer.append(float(predicted_critic_value.item()))
            # Save the critic's estimate for the next state, V(s'), or 0 after a
            # true termination. This is used in the temporal-difference target.
            # မြန်မာ: next state future value ခန့်မှန်းချက်ကိုသိမ်းတယ်။
            next_value_buffer.append(bootstrap_value)

            # Move the rollout forward. The next state becomes the current state
            # for the next loop iteration.
            # မြန်မာ: next_observation ကို နောက် loop ရဲ့ current observation
            # အဖြစ်ပြောင်းထားတယ်။
            observation = next_observation
            # Track the current episode return for logging and the progress plot.
            # TRACKING: accumulate reward only for reporting, not for PPO update.
            # မြန်မာ: episode reward ကို terminal မှာပြဖို့ပဲစုထားတာ။ PPO math မဟုတ်ဘူး။
            current_episode_reward += reward
            # Count one control step. One control step may contain multiple
            # MuJoCo physics substeps inside apply_action().
            # မြန်မာ: control step တစ်ခုတိုးတယ်။ apply_action() အတွင်းမှာ
            # MuJoCo substep အများကြီးရှိနိုင်တယ်။
            completed_control_steps += 1

            if episode_finished:
                # Record where the episode ended and how much reward it earned.
                # TRACKING: used for terminal average reward logging.
                # မြန်မာ: episode ပြီးသွားတဲ့ reward ကို logging အတွက်သိမ်းတယ်။
                finished_episode_rewards.append(current_episode_reward)
                # Print a short smoothed reward using the last 20 finished
                # episodes. This is easier to read than one noisy episode reward.
                # မြန်မာ: နောက်ဆုံး episode 20 ခုရဲ့ average reward ကိုပြတာက
                # reward တစ်ခုချင်းထက် ပိုဖတ်ရလွယ်တယ်။
                average_recent_reward: float = float(np.mean(finished_episode_rewards[-20:]))
                print(
                    f"step={completed_control_steps} "
                    f"episode_reward={current_episode_reward:.2f} "
                    f"average_reward={average_recent_reward:.2f}"
                )
                # Start counting reward for the next episode.
                # TRACKING: reset the reporting-only episode reward counter.
                # မြန်မာ: episode အသစ်အတွက် reward counter ကို 0 ပြန်ထားတယ်။
                current_episode_reward = 0.0
                # Reset with the curriculum start angle for the current training
                # stage: early training starts near upright, then widens, then
                # eventually starts hanging downward.
                # မြန်မာ: training stage အလိုက် start angle အသစ်နဲ့ environment ကို reset လုပ်တယ်။
                environment.reset(pole_angle=sample_start_angle(completed_control_steps))
                # reset() changes the MuJoCo state; get_observation() reads the
                # new starting observation for the next episode.
                # မြန်မာ: reset ပြီးတဲ့ starting observation ကို ObservationValue
                # အဖြစ်ယူထားတယ်။ နောက် loop မှာ .to_tensor(...) သုံးနိုင်ဖို့ပါ။
                observation = environment.get_observation()

            if completed_control_steps >= total_timesteps:
                # Stop collecting this rollout early if the requested training
                # length has been reached. The partial rollout is still used for
                # one final PPO update below.
                # မြန်မာ: target step ပြည့်သွားရင် rollout စုတာရပ်တယ်။ partial
                # rollout ကိုလည်း နောက်ဆုံး PPO update အတွက်သုံးမယ်။
                break

        # The rollout loop above collected Python lists. PPO trains faster when
        # all rollout data is packed into Torch tensors, so this block converts
        # each list into a batch tensor on the selected CPU/GPU/MPS device.
        # မြန်မာ: အပေါ်က rollout loop မှာ Python list တွေနဲ့ data စုထားတယ်။
        # PPO update လုပ်ဖို့ အဲဒီ list တွေကို Torch tensor batch တွေအဖြစ်ပြောင်းတယ်။
        observation_batch: torch.Tensor = torch.as_tensor(
            # np.array makes a 2D table: one row per time step, one column per
            # observation feature. Example shape: (2048, 5).
            # မြန်မာ: observation_buffer ကို row/column table အဖြစ်ပြောင်းတယ်။
            # ဥပမာ shape က (2048, 5) ဖြစ်နိုင်တယ်။
            np.array(observation_buffer),
            # Neural networks usually train with float32; it is faster and uses
            # less memory than float64.
            # မြန်မာ: neural network training အတွက် float32 က memory ပိုနည်းပြီးမြန်တယ်။
            dtype=torch.float32,
            # Put the tensor on the same device as the network so PyTorch does
            # not fail with a CPU-vs-GPU device mismatch during the update.
            # မြန်မာ: tensor ကို network ရှိတဲ့ device ပေါ်တင်ထားမှ CPU/GPU mismatch မဖြစ်ဘူး။
            device=selected_device,
        )
        raw_action_batch: torch.Tensor = torch.as_tensor(
            # Raw actions are the unsquashed Gaussian samples saved during
            # rollout. PPO re-scores these exact actions under the new policy.
            # မြန်မာ: raw_action_batch က rollout တုန်းက sample လုပ်ခဲ့တဲ့ exact
            # raw actions တွေ။ PPO က policy အသစ်နဲ့ ပြန် score လုပ်မယ်။
            np.array(raw_action_buffer),
            dtype=torch.float32,
            device=selected_device,
        )
        old_log_probability_batch: torch.Tensor = torch.as_tensor(
            # These are the old log probabilities from the policy that collected
            # the rollout. PPO compares them with new log probabilities to get
            # the policy ratio.
            # မြန်မာ: old_log_probability_batch က rollout စုတုန်းက policy ရဲ့
            # action likelihood score တွေ။ policy ratio တွက်ဖို့သုံးတယ်။
            log_probability_buffer,
            dtype=torch.float32,
            device=selected_device,
        )
        reward_batch: torch.Tensor = torch.as_tensor(
            # One immediate reward for each environment step in the rollout.
            # မြန်မာ: reward_batch က rollout step တစ်ခုစီရဲ့ immediate reward။
            reward_buffer,
            dtype=torch.float32,
            device=selected_device,
        )
        termination_batch: torch.Tensor = torch.as_tensor(
            # 1.0 means the episode truly ended. 0.0 means it continued or only
            # timed out. GAE uses this to stop future credit after real endings.
            # မြန်မာ: 1.0 ဆိုရင် true termination, 0.0 ဆိုရင် မပြီးသေးတာ
            # သို့မဟုတ် timeout ပဲဖြစ်တာ။ GAE က future reward ဖြတ်ဖို့သုံးတယ်။
            termination_buffer,
            dtype=torch.float32,
            device=selected_device,
        )
        value_batch: torch.Tensor = torch.as_tensor(
            # Critic predictions V(s) for each current state in the rollout.
            # These are what the critic expected before seeing the next reward.
            # မြန်မာ: value_batch က current state တစ်ခုစီအတွက် critic ခန့်မှန်းတဲ့ V(s)။
            value_buffer,
            dtype=torch.float32,
            device=selected_device,
        )
        next_value_batch: torch.Tensor = torch.as_tensor(
            # Critic predictions V(next_state), or 0 after true termination.
            # These let GAE estimate future reward beyond the immediate reward.
            # မြန်မာ: next_value_batch က next state ရဲ့ future value ခန့်မှန်းချက်။
            # true termination ဖြစ်ရင် 0 ဖြစ်တယ်။
            next_value_buffer,
            dtype=torch.float32,
            device=selected_device,
        )

        # GAE turns rewards and value predictions into two training targets:
        # - advantage_batch: how much better or worse each action was than the
        #   critic expected. The actor uses this to learn which actions to favor.
        # - return_batch: the target value the critic should learn to predict.
        # Tiny sample from the example in gae.py:
        # reward=[1.0, 1.0], value=[0.5, 0.5] can return
        # advantage_batch=[1.46525, 0.5] and return_batch=[1.96525, 1.0].
        # မြန်မာ: GAE က reward နဲ့ critic value တွေကိုသုံးပြီး actor အတွက်
        # advantage_batch နဲ့ critic အတွက် return_batch ကိုတွက်ပေးတယ်။
        advantage_batch, return_batch = calculate_gae(
            reward_batch,
            termination_batch,
            value_batch,
            next_value_batch,
        )

        # Run the PPO learning step on this rollout. This updates the actor and
        # critic weights using minibatches, clipped policy ratios, critic loss,
        # entropy bonus, and gradient clipping inside ppo_update().
        # မြန်မာ: ဒီ rollout batch ကိုသုံးပြီး PPO update လုပ်တယ်။ actor နဲ့
        # critic network weights တွေ ဒီ function ထဲမှာပြောင်းသွားမယ်။
        ppo_update(
            # The actor-critic network whose weights will be changed.
            network,
            # Adam optimizer that applies the gradient update to the network.
            optimizer,
            # States observed during rollout.
            observation_batch,
            # Exact raw actions sampled during rollout.
            raw_action_batch,
            # Old action likelihood scores from before the update.
            old_log_probability_batch,
            # Actor learning signal: positive means "do this more often";
            # negative means "do this less often."
            advantage_batch,
            # Critic learning target: what V(s) should move toward.
            return_batch,
        )
        # Count one completed PPO update. One update happens after each rollout,
        # not after each single environment step.
        # မြန်မာ: rollout တစ်ခုပြီးတိုင်း PPO update တစ်ခါရေတွက်တယ်။ step တစ်ခုချင်းမဟုတ်ဘူး။
        completed_ppo_updates += 1

        # Print progress so the terminal shows that learning is still moving.
        # မြန်မာ: training မရပ်သေးဘူးဆိုတာ terminal မှာမြင်ရဖို့ progress print လုပ်တယ်။
        print(f"ppo_update_completed total_steps={completed_control_steps}")

        # Evaluation is slower than normal training, so do it only every
        # EVALUATION_INTERVAL updates, and always once at the very end.
        # မြန်မာ: evaluation က training ထက်နှေးလို့ update တိုင်းမလုပ်ဘူး။
        # interval ပြည့်တဲ့အခါနဲ့ နောက်ဆုံးမှာပဲလုပ်တယ်။
        if completed_ppo_updates % EVALUATION_INTERVAL == 0 or completed_control_steps >= total_timesteps:
            # Test the deterministic policy from the hard starting condition:
            # pole hanging downward. The score is the fraction of the final
            # window where the pole stayed near upright.
            # မြန်မာ: policy ကို အခက်ဆုံး start ဖြစ်တဲ့ pole အောက်ကနေစပြီးစမ်းတယ်။
            # score က နောက်ဆုံး window ထဲမှာ မတ်တတ်နားဘယ်လောက်ကြာကြာရှိလဲဆိုတာ။
            evaluation_score = evaluate_from_downward()
            print(
                f"evaluation_from_downward total_steps={completed_control_steps} "
                f"score={evaluation_score:.3f}"
            )
            # If this evaluation is the best so far, save the checkpoint and
            # remember these weights so they can be restored at the end.
            # မြန်မာ: score က အရင်အကောင်းဆုံးထက်ကောင်းရင် checkpoint သိမ်းပြီး
            # best weights အဖြစ်မှတ်ထားတယ်။
            if evaluation_score > best_evaluation_score:
                best_evaluation_score = evaluation_score
                best_network_weights = copy.deepcopy(network.state_dict())
                save_checkpoint(checkpoint_path, network)
                print(
                    f"best_policy_updated total_steps={completed_control_steps} "
                    f"evaluation_score={best_evaluation_score:.3f} path={checkpoint_path}"
                )

    network.load_state_dict(best_network_weights)
    # မြန်မာ: training ပြီးရင် နောက်ဆုံး weights မဟုတ်ဘဲ evaluation အကောင်းဆုံး
    # weights ကိုပြန်တင်တယ်။
    save_checkpoint(checkpoint_path, network)
    # မြန်မာ: အကောင်းဆုံး policy ကို checkpoint file ထဲသိမ်းတယ်။
    print(f"best_policy_restored evaluation_score={best_evaluation_score:.3f}")
    print(f"checkpoint_saved total_steps={completed_control_steps} path={checkpoint_path}")
    environment.close()
    evaluation_environment.close()
    # မြန်မာ: environment နှစ်ခုကို close လုပ်ပြီး trained network ကိုပြန်ပေးတယ်။
    return network







### Explanation
#
# Big picture:
#   collect data (no learning) -> score with GAE -> learn with PPO update
#
# During the rollout loop there is NO backward() and NO weight update.
# torch.no_grad() is used. The network only predicts actions/values so we can
# store experience. Learning happens later inside ppo_update().
#
# Rollout + PPO update flow:
#
# 1. Get the current observation.
#    This observation is the current state from the environment.
#
# 2. Pass the observation into predict_action_and_value under torch.no_grad().
#    Prediction only. No backward(). Unpacked as:
#    - predicted_action: tanh-squashed action, used by MuJoCo.
#    - predicted_raw_action: Gaussian sample, saved for PPO re-scoring.
#    - predicted_log_probability: becomes the "old" log probability.
#    - _: entropy, ignored during rollout collection.
#    - predicted_critic_value: V(s_t) for the CURRENT state.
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
#    predict_action_and_value here (that would sample an unused next action).
#    After a true termination, bootstrap_value = 0 instead of calling the net.
#
#    Why predict value twice?
#      V(s_t)     = predict_action_and_value     -> value_batch
#      V(s_{t+1}) = predict_critic_value    -> next_value_batch
#    GAE needs both for:
#      δ = reward + γ · V(s_{t+1}) − V(s_t)
#
# 5. Store rollout data into buffers (still no learning):
#    observation, raw_action, old log probability, reward, termination flag,
#    V(s_t), and V(s_{t+1}) / bootstrap value.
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
# ppo_update ထဲမှာ network ပြန်ခေါ်၊ loss တွက်၊ backward()/step() လုပ်။
#
# Value နှစ်ခါခန့်မှန်းရတာက state နှစ်ခုမို့: လက်ရှိ V(s_t) နဲ့
# နောက် state V(s_{t+1})။ တူညီတဲ့ prediction နှစ်ခါမဟုတ်ဘူး။
