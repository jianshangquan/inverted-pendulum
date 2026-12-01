from __future__ import annotations

import copy

import numpy as np
import torch
from torch import optim

from action import to_numpy_action
from buffer_store import BufferStore, RolloutBatches
from checkpoint import Checkpoint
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
from device import Device
from env import CartPoleEnv, wrap
from gae import calculate_gae
from network import ActorCriticNetwork
from observation_value import ObservationValue
from ppo_update import ppo_update


def train(
    total_timesteps: int = TOTAL_TIMESTEPS,
    seed: int = SEED,
    checkpoint_path=CHECKPOINT_PATH,
    initial_network: ActorCriticNetwork | None = None,
) -> ActorCriticNetwork:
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

    checkpoint = Checkpoint(checkpoint_path)
    selected_device = Device.training_device()
    environment = CartPoleEnv()
    evaluation_environment = CartPoleEnv()
    network: ActorCriticNetwork = (
        initial_network.to(selected_device)
        if initial_network is not None
        else ActorCriticNetwork().to(selected_device)
    )
    network.train()
    optimizer: optim.Optimizer = optim.Adam(network.parameters(), lr=LEARNING_RATE)

    completed_control_steps = 0
    # TRACKING: total reward inside the current episode. This is only for
    # TRACKING: terminal logging, not for PPO math.
    current_episode_reward = 0.0
    # TRACKING: recent episode rewards for terminal average logging.
    finished_episode_rewards: list[float] = []
    best_evaluation_score: float = float("-inf")
    best_network_weights: dict[str, torch.Tensor] = copy.deepcopy(network.state_dict())
    completed_ppo_updates: int = 0

    def sample_start_angle(completed_steps: int) -> float:
        if completed_steps < BALANCE_TIMESTEPS:
            return float(np.random.uniform(-BALANCE_ANGLE_SPREAD, BALANCE_ANGLE_SPREAD))
        if completed_steps < BALANCE_TIMESTEPS + WIDEN_TIMESTEPS:
            widening_progress = (completed_steps - BALANCE_TIMESTEPS) / WIDEN_TIMESTEPS
            angle_spread = BALANCE_ANGLE_SPREAD + widening_progress * (np.pi - BALANCE_ANGLE_SPREAD)
            return float(np.random.uniform(-angle_spread, angle_spread))
        return float(np.pi + np.random.uniform(-DOWNWARD_ANGLE_NOISE, DOWNWARD_ANGLE_NOISE))

    def evaluate_from_downward(evaluation_episode_count: int = 3) -> float:
        was_in_training_mode = network.training
        network.eval()
        evaluation_scores: list[float] = []
        try:
            for _ in range(evaluation_episode_count):
                evaluation_environment.reset(pole_angle=np.pi)
                observation = evaluation_environment.get_observation()
                upright_history: list[float] = []
                for _ in range(evaluation_environment.max_episode_steps):
                    observation_as_tensor = observation.to_tensor(selected_device)
                    with torch.no_grad():
                        action, _ = network.act_deterministic(observation_as_tensor)
                    observation, _, terminated, truncated, _ = evaluation_environment.step(
                        to_numpy_action(action)
                    )
                    pole_angle = wrap(evaluation_environment.get_raw_pole_angle())
                    upright_history.append(float(abs(pole_angle) < EVALUATION_UPRIGHT_ANGLE))
                    if terminated or truncated:
                        break
                final_window = upright_history[-200:]
                evaluation_scores.append(float(np.mean(final_window)) if final_window else 0.0)
        finally:
            network.train(was_in_training_mode)
        return float(np.mean(evaluation_scores))

    environment.reset(pole_angle=sample_start_angle(completed_control_steps))
    observation = environment.get_observation()
    print(
        f"cart-pole PPO force±{environment.force_limit:.0f}N "
        f"control={CONTROL_TIMESTEP:.3f}s "
        f"steps={total_timesteps} device={selected_device}"
    )

    while completed_control_steps < total_timesteps:
        buffer_store = BufferStore()

        for _ in range(ROLLOUT_STEPS):
            observation_as_tensor = observation.to_tensor(selected_device)

            with torch.no_grad():
                (
                    predicted_action,
                    predicted_raw_action,
                    predicted_log_probability,
                    _,
                    predicted_critic_value,
                ) = network.predict_action_and_value(observation_as_tensor)

            predicted_force_command: float = environment.apply_action(to_numpy_action(predicted_action))
            next_observation: ObservationValue = environment.get_observation()
            reward, _ = environment.calculate_score_of_given_observation(
                next_observation,
                predicted_force_command,
            )
            terminated: bool = environment.is_terminated(next_observation)
            truncated: bool  = environment.is_truncated()
            episode_finished: bool = terminated or truncated

            if terminated:
                bootstrap_value = 0.0
            else:
                next_observation_as_tensor: torch.Tensor = next_observation.to_tensor(selected_device)
                with torch.no_grad():
                    predicted_next_critic_value: torch.Tensor = network.predict_critic_value(
                        next_observation_as_tensor
                    )
                bootstrap_value: float = float(predicted_next_critic_value.item())

            buffer_store.append(
                observation=np.asarray(observation, dtype=np.float32),
                raw_action=predicted_raw_action.cpu().numpy()[0],
                log_probability=float(predicted_log_probability.item()),
                reward=reward,
                terminated=terminated,
                value=float(predicted_critic_value.item()),
                next_value=bootstrap_value,
            )

            observation: ObservationValue = next_observation
            # TRACKING: accumulate reward only for reporting, not for PPO update.
            current_episode_reward += reward
            completed_control_steps += 1

            if episode_finished:
                # TRACKING: used for terminal average reward logging.
                finished_episode_rewards.append(current_episode_reward)
                average_recent_reward: float = float(np.mean(finished_episode_rewards[-20:]))
                print(
                    f"step={completed_control_steps} "
                    f"episode_reward={current_episode_reward:.2f} "
                    f"average_reward={average_recent_reward:.2f}"
                )
                # TRACKING: reset the reporting-only episode reward counter.
                current_episode_reward = 0.0
                environment.reset(pole_angle=sample_start_angle(completed_control_steps))
                observation = environment.get_observation()

            if completed_control_steps >= total_timesteps:
                break

        batches: RolloutBatches = buffer_store.to_batches(selected_device)

        advantage_batch, return_batch = calculate_gae(
            batches.reward_batch,
            batches.termination_batch,
            batches.value_batch,
            batches.next_value_batch,
        )

        ppo_update(
            network,
            optimizer,
            batches.observation_batch,
            batches.raw_action_batch,
            batches.old_log_probability_batch,
            advantage_batch,
            return_batch,
        )
        completed_ppo_updates += 1

        print(f"ppo_update_completed total_steps={completed_control_steps}")

        if completed_ppo_updates % EVALUATION_INTERVAL == 0 or completed_control_steps >= total_timesteps:
            evaluation_score = evaluate_from_downward()
            print(
                f"evaluation_from_downward total_steps={completed_control_steps} "
                f"score={evaluation_score:.3f}"
            )
            if evaluation_score > best_evaluation_score:
                best_evaluation_score = evaluation_score
                best_network_weights = copy.deepcopy(network.state_dict())
                checkpoint.save(network)
                print(
                    f"best_policy_updated total_steps={completed_control_steps} "
                    f"evaluation_score={best_evaluation_score:.3f} path={checkpoint.checkpoint_path}"
                )

    network.load_state_dict(best_network_weights)
    checkpoint.save(network)
    print(f"best_policy_restored evaluation_score={best_evaluation_score:.3f}")
    print(
        f"checkpoint_saved total_steps={completed_control_steps} "
        f"path={checkpoint.checkpoint_path}"
    )
    environment.close()
    evaluation_environment.close()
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
