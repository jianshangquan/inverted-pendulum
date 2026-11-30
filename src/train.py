from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from action import convert_to_observation_tensor, to_numpy_action
from checkpoint import save_checkpoint
from config import (
    BALANCE_ANGLE_SPREAD,
    BALANCE_TIMESTEPS,
    CHECKPOINT_PATH,
    CLIP_EPSILON,
    CONTROL_TIMESTEP,
    DOWNWARD_ANGLE_NOISE,
    EVALUATION_INTERVAL,
    EVALUATION_UPRIGHT_ANGLE,
    ENTROPY_COEFFICIENT,
    GAE_LAMBDA,
    GAMMA,
    LEARNING_RATE,
    MAX_GRAD_NORM,
    MINIBATCH_SIZE,
    ROLLOUT_STEPS,
    SEED,
    TOTAL_TIMESTEPS,
    TRAINING_PLOT_PATH,
    UPDATE_EPOCHS,
    VALUE_COEFFICIENT,
    WIDEN_TIMESTEPS,
)
from device import training_device as choose_training_device
from env import CartPoleEnv, wrap
from network import ActorCritic
from training_plot import save_training_plot


def calculate_gae(
    reward_batch: torch.Tensor,
    termination_batch: torch.Tensor,
    value_batch: torch.Tensor,
    next_value_batch: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    advantage_batch = torch.zeros_like(reward_batch)
    credit_from_later_steps = 0.0

    for time_index in reversed(range(len(reward_batch))):
        # A fall cuts future credit. next_value_batch is already 0 after a fall,
        # or the critic value of the next state after a timeout or continue.
        next_state_still_counts = 1.0 - termination_batch[time_index]
        better_than_expected = (
            reward_batch[time_index]
            + GAMMA * next_value_batch[time_index] * next_state_still_counts
            - value_batch[time_index]
        )
        credit_from_later_steps = (
            better_than_expected
            + GAMMA * GAE_LAMBDA * next_state_still_counts * credit_from_later_steps
        )
        advantage_batch[time_index] = credit_from_later_steps

    return_batch = advantage_batch + value_batch
    return advantage_batch, return_batch


def ppo_update(
    network: ActorCritic,
    optimizer: optim.Optimizer,
    observation_batch: torch.Tensor,
    raw_action_batch: torch.Tensor,
    old_log_probability_batch: torch.Tensor,
    advantage_batch: torch.Tensor,
    return_batch: torch.Tensor,
) -> None:
    total_sample_count = len(observation_batch)

    for _ in range(UPDATE_EPOCHS):
        shuffled_sample_order = torch.randperm(total_sample_count, device=observation_batch.device)

        for minibatch_start in range(0, total_sample_count, MINIBATCH_SIZE):
            minibatch_indices = shuffled_sample_order[minibatch_start : minibatch_start + MINIBATCH_SIZE]

            minibatch_observations = observation_batch[minibatch_indices]
            minibatch_raw_actions = raw_action_batch[minibatch_indices]
            minibatch_old_log_probabilities = old_log_probability_batch[minibatch_indices]
            minibatch_advantages = advantage_batch[minibatch_indices]
            minibatch_returns = return_batch[minibatch_indices]

            _, _, new_log_probabilities, entropy, new_values = network.get_action_and_value(
                minibatch_observations,
                minibatch_raw_actions,
            )

            probability_ratio = torch.exp(new_log_probabilities - minibatch_old_log_probabilities)
            minibatch_advantages = (minibatch_advantages - minibatch_advantages.mean()) / (
                minibatch_advantages.std(unbiased=False) + 1e-8
            )

            unclipped_policy_objective = probability_ratio * minibatch_advantages
            clipped_policy_objective = (
                torch.clamp(probability_ratio, 1.0 - CLIP_EPSILON, 1.0 + CLIP_EPSILON)
                * minibatch_advantages
            )
            actor_loss = -torch.minimum(unclipped_policy_objective, clipped_policy_objective).mean()

            critic_loss = VALUE_COEFFICIENT * (minibatch_returns - new_values).pow(2).mean()
            entropy_bonus = entropy.mean()

            total_loss = actor_loss + critic_loss - ENTROPY_COEFFICIENT * entropy_bonus

            optimizer.zero_grad()
            total_loss.backward()
            nn.utils.clip_grad_norm_(network.parameters(), MAX_GRAD_NORM)
            optimizer.step()


def train(
    total_timesteps: int = TOTAL_TIMESTEPS,
    seed: int = SEED,
    checkpoint_path=CHECKPOINT_PATH,
    initial_network: ActorCritic | None = None,
) -> ActorCritic:
    torch.manual_seed(seed)
    np.random.seed(seed)

    selected_device = choose_training_device()
    environment = CartPoleEnv()
    evaluation_environment = CartPoleEnv()
    network: ActorCritic = (
        initial_network.to(selected_device)
        if initial_network is not None
        else ActorCritic().to(selected_device)
    )
    network.train()  # switch to training mode
    optimizer: optim.Optimizer = optim.Adam(network.parameters(), lr=LEARNING_RATE)

    completed_control_steps = 0
    current_episode_reward = 0.0
    finished_episode_steps: list[int] = []
    finished_episode_rewards: list[float] = []
    evaluation_steps: list[int] = []
    evaluation_scores: list[float] = []
    best_evaluation_score = float("-inf")
    best_network_weights = copy.deepcopy(network.state_dict())
    completed_ppo_updates = 0
    training_plot_disabled = False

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
                    observation_as_tensor = convert_to_observation_tensor(observation, selected_device)
                    with torch.no_grad():
                        action, _ = network.act_deterministic(observation_as_tensor)
                    observation, _, terminated, truncated, _ = evaluation_environment.step(
                        to_numpy_action(action)
                    )
                    pole_angle = wrap(float(evaluation_environment.data.qpos[1]))
                    upright_history.append(float(abs(pole_angle) < EVALUATION_UPRIGHT_ANGLE))
                    if terminated or truncated:
                        break
                final_window = upright_history[-200:]
                evaluation_scores.append(float(np.mean(final_window)) if final_window else 0.0)
        finally:
            network.train(was_in_training_mode)
        return float(np.mean(evaluation_scores))

    def maybe_update_best(evaluation_score: float) -> None:
        nonlocal best_evaluation_score, best_network_weights
        if evaluation_score > best_evaluation_score:
            best_evaluation_score = evaluation_score
            best_network_weights = copy.deepcopy(network.state_dict())
            save_checkpoint(checkpoint_path, network)
            print(
                f"best_policy_updated total_steps={completed_control_steps} "
                f"evaluation_score={best_evaluation_score:.3f} path={checkpoint_path}"
            )

    def maybe_save_training_plot() -> None:
        nonlocal training_plot_disabled
        if training_plot_disabled:
            return
        try:
            save_training_plot(
                finished_episode_steps,
                finished_episode_rewards,
                evaluation_steps,
                evaluation_scores,
            )
        except ImportError as error:
            training_plot_disabled = True
            print(f"training_plot_skipped install_matplotlib={error}")
        except Exception as error:
            training_plot_disabled = True
            print(f"training_plot_disabled error={error}")

    environment.reset(pole_angle=sample_start_angle(completed_control_steps))
    observation: np.ndarray = environment.get_observation()
    print(
        f"cart-pole PPO force±{environment.force_limit:.0f}N "
        f"control={CONTROL_TIMESTEP:.3f}s "
        f"steps={total_timesteps} device={selected_device} plot={TRAINING_PLOT_PATH}"
    )

    while completed_control_steps < total_timesteps:
        observation_buffer: list[np.ndarray] = []
        raw_action_buffer: list[np.ndarray] = []
        log_probability_buffer: list[float] = []
        reward_buffer: list[float] = []
        termination_buffer: list[float] = []
        value_buffer: list[float] = []
        next_value_buffer: list[float] = []

        for _ in range(ROLLOUT_STEPS):
            # Convert the current NumPy observation from the environment into a
            # batch-1 Torch tensor on the selected training device. The network
            # expects a batch dimension, so one state becomes shape (1, features).
            observation_as_tensor = convert_to_observation_tensor(observation, selected_device)

            # We are collecting experience here, not updating weights yet.
            # no_grad() avoids building a large computation graph for every
            # environment step, which saves memory and keeps rollout collection fast.
            with torch.no_grad():
                # Ask the actor-critic for one sampled action and the extra values
                # PPO needs later:
                # - action: tanh-squashed action in [-1, 1], sent to MuJoCo.
                # - raw_action: unsquashed Gaussian sample, saved so PPO can
                #   re-score the exact same sample during the update.
                # - log_probability: how likely raw_action was under the old
                #   policy. PPO compares this old score with a new score later.
                # - value_estimate: critic estimate V(s). Here s means the
                #   current state/observation, and V(s) means "how much future
                #   reward the critic expects from this state." It is not the
                #   immediate reward from this step; GAE compares expected future
                #   reward with what actually happened.
                # The underscore ignores entropy during rollout because entropy
                # is only needed inside the PPO update loss.
                action, raw_action, log_probability, _, value_estimate = network.get_action_and_value(
                    observation_as_tensor
                )

            # Send the squashed action to MuJoCo. to_numpy_action() moves the
            # tensor to CPU, detaches it from Torch, and removes the batch dim.
            # The batch dimension is the leading "how many examples at once"
            # dimension. Here we only asked for one action, so the network gives
            # shape (1, action_size). MuJoCo wants just one action vector, shape
            # (action_size,), so to_numpy_action() removes that leading 1.
            # The environment returns the next state, reward, and whether the
            # episode ended because of failure or timeout.
            next_observation, reward, terminated, truncated, _ = environment.step(
                to_numpy_action(action)
            )
            # Gym-style environments split endings into two cases:
            # - terminated: the task ended naturally, for example the cart fell
            #   outside the rail or the caught pole fell too far.
            # - truncated: the episode hit the maximum length.
            # Either one means this episode is over and should be reset.
            episode_finished = terminated or truncated

            if terminated:
                # If the episode truly terminated, there is no future state to
                # learn value from. Future credit stops here, so bootstrap with 0.
                # bootstrap_value means "the critic's estimate of future reward
                # from the next state." After true termination, there is no useful
                # next state, so that future value is exactly 0.
                bootstrap_value = 0.0
            else:
                # If the episode only timed out, or if it is still continuing,
                # the next state has future value. Estimate V(next_state) so GAE
                # can include expected future reward beyond this one step. This
                # predicted V(next_state) is the bootstrap_value.
                # Convert the next observation into the tensor shape/device that
                # the network expects, just like we did for the current state.
                next_observation_as_tensor = convert_to_observation_tensor(next_observation, selected_device)
                # We only need a prediction, not a training update, so do not
                # record gradients for this forward pass.
                with torch.no_grad():
                    # The network returns (action_mean, state_value). For
                    # bootstrapping we do not need the next action mean, only the
                    # critic's estimate V(next_state), so the first output is _.
                    _, next_value_estimate = network(next_observation_as_tensor)
                # next_value_estimate is a one-element tensor. item() extracts
                # that single scalar, then float() stores a plain Python number
                # in the rollout buffer.
                bootstrap_value = float(next_value_estimate.item())

            # Save the state before the action. PPO trains on (state, action,
            # reward, next_value) tuples collected by the old policy.
            observation_buffer.append(observation)
            # Save the raw Gaussian action, not the tanh-squashed action. The
            # policy distribution lives in raw-action space, and the tanh
            # correction in network.py handles the squashed force probability.
            raw_action_buffer.append(raw_action.cpu().numpy()[0])
            # Save the old log probability before the policy changes. During the
            # update, PPO computes exp(new_log_prob - old_log_prob).
            log_probability_buffer.append(float(log_probability.item()))
            # Save the immediate reward from this one environment step.
            reward_buffer.append(reward)
            # Save 1.0 for true termination and 0.0 otherwise. GAE uses this to
            # cut future credit across real failures, but not across timeouts.
            termination_buffer.append(float(terminated))
            # Save the critic's estimate for the current state, V(s).
            value_buffer.append(float(value_estimate.item()))
            # Save the critic's estimate for the next state, V(s'), or 0 after a
            # true termination. This is used in the temporal-difference target.
            next_value_buffer.append(bootstrap_value)

            # Move the rollout forward. The next state becomes the current state
            # for the next loop iteration.
            observation = next_observation
            # Track the current episode return for logging and the progress plot.
            current_episode_reward += reward
            # Count one control step. One control step may contain multiple
            # MuJoCo physics substeps inside environment.step().
            completed_control_steps += 1

            if episode_finished:
                # Record where the episode ended and how much reward it earned.
                # These lists feed the training-progress graph.
                finished_episode_steps.append(completed_control_steps)
                finished_episode_rewards.append(current_episode_reward)
                # Print a short smoothed reward using the last 20 finished
                # episodes. This is easier to read than one noisy episode reward.
                average_recent_reward = float(np.mean(finished_episode_rewards[-20:]))
                print(
                    f"step={completed_control_steps} "
                    f"episode_reward={current_episode_reward:.2f} "
                    f"average_reward={average_recent_reward:.2f}"
                )
                # Start counting reward for the next episode.
                current_episode_reward = 0.0
                # Reset with the curriculum start angle for the current training
                # stage: early training starts near upright, then widens, then
                # eventually starts hanging downward.
                environment.reset(pole_angle=sample_start_angle(completed_control_steps))
                # reset() changes the MuJoCo state; get_observation() reads the
                # new starting observation for the next episode.
                observation = environment.get_observation()

            if completed_control_steps >= total_timesteps:
                # Stop collecting this rollout early if the requested training
                # length has been reached. The partial rollout is still used for
                # one final PPO update below.
                break

        # The rollout loop above collected Python lists. PPO trains faster when
        # all rollout data is packed into Torch tensors, so this block converts
        # each list into a batch tensor on the selected CPU/GPU/MPS device.
        observation_batch = torch.as_tensor(
            # np.array makes a 2D table: one row per time step, one column per
            # observation feature. Example shape: (2048, 5).
            np.array(observation_buffer),
            # Neural networks usually train with float32; it is faster and uses
            # less memory than float64.
            dtype=torch.float32,
            # Put the tensor on the same device as the network so PyTorch does
            # not fail with a CPU-vs-GPU device mismatch during the update.
            device=selected_device,
        )
        raw_action_batch = torch.as_tensor(
            # Raw actions are the unsquashed Gaussian samples saved during
            # rollout. PPO re-scores these exact actions under the new policy.
            np.array(raw_action_buffer),
            dtype=torch.float32,
            device=selected_device,
        )
        old_log_probability_batch = torch.as_tensor(
            # These are the old log probabilities from the policy that collected
            # the rollout. PPO compares them with new log probabilities to get
            # the policy ratio.
            log_probability_buffer,
            dtype=torch.float32,
            device=selected_device,
        )
        reward_batch = torch.as_tensor(
            # One immediate reward for each environment step in the rollout.
            reward_buffer,
            dtype=torch.float32,
            device=selected_device,
        )
        termination_batch = torch.as_tensor(
            # 1.0 means the episode truly ended. 0.0 means it continued or only
            # timed out. GAE uses this to stop future credit after real endings.
            termination_buffer,
            dtype=torch.float32,
            device=selected_device,
        )
        value_batch = torch.as_tensor(
            # Critic predictions V(s) for each current state in the rollout.
            # These are what the critic expected before seeing the next reward.
            value_buffer,
            dtype=torch.float32,
            device=selected_device,
        )
        next_value_batch = torch.as_tensor(
            # Critic predictions V(next_state), or 0 after true termination.
            # These let GAE estimate future reward beyond the immediate reward.
            next_value_buffer,
            dtype=torch.float32,
            device=selected_device,
        )

        # GAE turns rewards and value predictions into two training targets:
        # - advantage_batch: how much better or worse each action was than the
        #   critic expected. The actor uses this to learn which actions to favor.
        # - return_batch: the target value the critic should learn to predict.
        advantage_batch, return_batch = calculate_gae(
            reward_batch,
            termination_batch,
            value_batch,
            next_value_batch,
        )

        # Run the PPO learning step on this rollout. This updates the actor and
        # critic weights using minibatches, clipped policy ratios, critic loss,
        # entropy bonus, and gradient clipping inside ppo_update().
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
        completed_ppo_updates += 1

        # Print progress so the terminal shows that learning is still moving.
        print(f"ppo_update_completed total_steps={completed_control_steps}")

        # Evaluation is slower than normal training, so do it only every
        # EVALUATION_INTERVAL updates, and always once at the very end.
        if completed_ppo_updates % EVALUATION_INTERVAL == 0 or completed_control_steps >= total_timesteps:
            # Test the deterministic policy from the hard starting condition:
            # pole hanging downward. The score is the fraction of the final
            # window where the pole stayed near upright.
            evaluation_score = evaluate_from_downward()
            print(
                f"evaluation_from_downward total_steps={completed_control_steps} "
                f"score={evaluation_score:.3f}"
            )
            # Save the x-axis and y-axis values for the training-progress plot.
            evaluation_steps.append(completed_control_steps)
            evaluation_scores.append(evaluation_score)
            # If this evaluation is the best so far, save the checkpoint and
            # remember these weights so they can be restored at the end.
            maybe_update_best(evaluation_score)
        # Save or refresh output/training-progress.png after every PPO update.
        # If matplotlib is missing or plotting fails, maybe_save_training_plot()
        # disables future plot attempts so training can continue.
        maybe_save_training_plot()

    network.load_state_dict(best_network_weights)
    save_checkpoint(checkpoint_path, network)
    print(f"best_policy_restored evaluation_score={best_evaluation_score:.3f}")
    print(f"checkpoint_saved total_steps={completed_control_steps} path={checkpoint_path}")
    environment.close()
    evaluation_environment.close()
    return network
