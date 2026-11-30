from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from action import to_numpy_action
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
from device import training_device as choose_training_device
from env import CartPoleEnv, wrap
from gae import calculate_gae
from network import ActorCritic


def ppo_update(
    # Actor-critic network being trained. The actor chooses actions; the critic
    # predicts state values.
    network: ActorCritic,
    # Optimizer that will change network weights after gradients are computed.
    optimizer: optim.Optimizer,
    # Batch of states collected during rollout. Example shape: (2048, 5).
    observation_batch: torch.Tensor,
    # Batch of unsquashed Gaussian actions sampled during rollout.
    # Example shape: (2048, 1).
    raw_action_batch: torch.Tensor,
    # Log probabilities from the old policy, saved during rollout. PPO compares
    # these with new log probabilities after the network changes.
    old_log_probability_batch: torch.Tensor,
    # Actor target from GAE. Positive means the sampled action was better than
    # expected; negative means it was worse than expected.
    advantage_batch: torch.Tensor,
    # Critic target from GAE. This is what the critic value prediction should
    # move toward.
    return_batch: torch.Tensor,
) -> None:
    """Run PPO optimization over one collected rollout.

    Objective: update the actor and critic using the rollout batch.

    How it works: shuffle rollout samples, split them into minibatches, re-score
    the old actions under the current policy, compute PPO's clipped actor loss,
    compute critic value loss, add an entropy bonus, then apply gradients.
    """
    # Number of rollout samples available for training. With the default config,
    # this is usually ROLLOUT_STEPS = 2048, except possibly the final partial
    # rollout near the end of training.
    total_sample_count = len(observation_batch)

    # Reuse the same collected rollout for several passes. PPO can learn more
    # from each environment sample this way.
    for _ in range(UPDATE_EPOCHS):
        # Create a random ordering of sample indices, such as [105, 7, 932, ...].
        # Shuffling prevents the network from learning only the time order of
        # the rollout and makes minibatches more mixed.
        shuffled_sample_order = torch.randperm(total_sample_count, device=observation_batch.device)

        # Walk through the shuffled indices in chunks of MINIBATCH_SIZE.
        # Example with MINIBATCH_SIZE=64: indices 0:64, 64:128, ...
        for minibatch_start in range(0, total_sample_count, MINIBATCH_SIZE):
            # Pick the index numbers for this minibatch.
            minibatch_indices = shuffled_sample_order[minibatch_start : minibatch_start + MINIBATCH_SIZE]

            # Gather the states for this minibatch.
            minibatch_observations = observation_batch[minibatch_indices]
            # Gather the exact raw actions sampled during rollout.
            minibatch_raw_actions = raw_action_batch[minibatch_indices]
            # Gather the old log probabilities for those same actions.
            minibatch_old_log_probabilities = old_log_probability_batch[minibatch_indices]
            # Gather the GAE advantages for actor learning.
            minibatch_advantages = advantage_batch[minibatch_indices]
            # Gather the return targets for critic learning.
            minibatch_returns = return_batch[minibatch_indices]

            # Re-score the old raw actions using the current network. Passing
            # minibatch_raw_actions tells get_action_and_value() not to sample a
            # new action, but to calculate how likely the old action is now.
            # We ignore the returned action and raw_action with underscores
            # because PPO only needs new_log_probabilities, entropy, and values.
            _, _, new_log_probabilities, entropy, new_values = network.get_action_and_value(
                minibatch_observations,
                minibatch_raw_actions,
            )

            # PPO ratio = new_probability / old_probability.
            # Because we store log probabilities, division becomes subtraction:
            # exp(log_new - log_old).
            # ratio > 1 means the new policy makes this action more likely.
            # ratio < 1 means the new policy makes this action less likely.
            probability_ratio = torch.exp(new_log_probabilities - minibatch_old_log_probabilities)
            # Normalize advantages inside this minibatch so they have mean 0 and
            # standard deviation 1. This keeps policy-gradient sizes more stable.
            # 1e-8 prevents division by zero if all advantages are identical.
            minibatch_advantages = (minibatch_advantages - minibatch_advantages.mean()) / (
                minibatch_advantages.std(unbiased=False) + 1e-8
            )

            # Unclipped objective: if advantage is positive, increase this
            # action's probability; if negative, decrease it.
            unclipped_policy_objective = probability_ratio * minibatch_advantages
            # Clipped objective: limit the ratio to a small range around 1.
            # This prevents the actor from changing too much in one update.
            clipped_policy_objective = (
                torch.clamp(probability_ratio, 1.0 - CLIP_EPSILON, 1.0 + CLIP_EPSILON)
                * minibatch_advantages
            )
            # PPO uses the smaller objective to be conservative. PyTorch
            # optimizers minimize losses, so the actor objective is negated.
            actor_loss = -torch.minimum(unclipped_policy_objective, clipped_policy_objective).mean()

            # Critic loss trains V(s). If new_values are far from minibatch_returns,
            # the squared error is large. VALUE_COEFFICIENT controls how strongly
            # this critic error affects total_loss.
            critic_loss = VALUE_COEFFICIENT * (minibatch_returns - new_values).pow(2).mean()
            # Entropy measures policy randomness. Higher entropy means the
            # Gaussian policy is still exploring.
            entropy_bonus = entropy.mean()

            # Total PPO loss:
            # - actor_loss improves action probabilities
            # - critic_loss improves value predictions
            # - entropy bonus is subtracted because more entropy is good for
            #   exploration, while the optimizer minimizes total_loss
            total_loss = actor_loss + critic_loss - ENTROPY_COEFFICIENT * entropy_bonus

            # Clear gradients from the previous minibatch before backprop.
            optimizer.zero_grad()
            # Compute gradients of total_loss with respect to network weights.
            total_loss.backward()
            # Clip gradient norm to avoid huge unstable weight updates.
            nn.utils.clip_grad_norm_(network.parameters(), MAX_GRAD_NORM)
            # Apply the Adam optimizer step to update network weights.
            optimizer.step()


def train(
    total_timesteps: int = TOTAL_TIMESTEPS,
    seed: int = SEED,
    checkpoint_path=CHECKPOINT_PATH,
    initial_network: ActorCritic | None = None,
) -> ActorCritic:
    """Train the PPO actor-critic network.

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
    """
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
    # TRACKING: total reward inside the current episode. This is only for
    # terminal logging, not for PPO math.
    current_episode_reward = 0.0
    # TRACKING: recent episode rewards for terminal average logging.
    finished_episode_rewards: list[float] = []
    best_evaluation_score = float("-inf")
    best_network_weights = copy.deepcopy(network.state_dict())
    completed_ppo_updates = 0

    def sample_start_angle(completed_steps: int) -> float:
        if completed_steps < BALANCE_TIMESTEPS:
            return float(np.random.uniform(-BALANCE_ANGLE_SPREAD, BALANCE_ANGLE_SPREAD))
        if completed_steps < BALANCE_TIMESTEPS + WIDEN_TIMESTEPS:
            widening_progress = (completed_steps - BALANCE_TIMESTEPS) / WIDEN_TIMESTEPS
            angle_spread = BALANCE_ANGLE_SPREAD + widening_progress * (np.pi - BALANCE_ANGLE_SPREAD)
            return float(np.random.uniform(-angle_spread, angle_spread))
        return float(np.pi + np.random.uniform(-DOWNWARD_ANGLE_NOISE, DOWNWARD_ANGLE_NOISE))

    def evaluate_from_downward(evaluation_episode_count: int = 3) -> float:
        # Evaluate the current policy from the hardest start: pole hanging down.
        # This function does not train or update weights. It only returns a
        # score telling us how often the pole stayed near upright.
        # Sample score: 0.0 means never upright, 1.0 means upright for the whole
        # final evaluation window.
        # Remember whether the network was in train mode so we can restore it.
        was_in_training_mode = network.training
        # Switch to eval mode for checking, not training. This tells PyTorch to
        # use evaluation behavior for layers that behave differently during
        # train vs test, such as Dropout or BatchNorm. This network mostly uses
        # Linear/Tanh layers, but eval mode is still the correct habit.
        network.eval()
        # One score per evaluation episode. Each score is in [0.0, 1.0].
        evaluation_scores: list[float] = []
        try:
            # Run several independent downward-start episodes and average them.
            for _ in range(evaluation_episode_count):
                # pi radians is hanging downward because upright is 0.
                evaluation_environment.reset(pole_angle=np.pi)
                observation = evaluation_environment.get_observation()
                # Store 1.0 for each step where the pole is near upright, else 0.0.
                upright_history: list[float] = []
                for _ in range(evaluation_environment.max_episode_steps):
                    # Convert the current ObservationValue into a batch-1 tensor.
                    observation_as_tensor = observation.to_tensor(selected_device)
                    with torch.no_grad():
                        # Deterministic action uses the actor mean, not random
                        # Gaussian sampling. Evaluation should measure the
                        # learned behavior, not exploration noise.
                        action, _ = network.act_deterministic(observation_as_tensor)
                    # Run the chosen action in the separate evaluation environment.
                    observation, _, terminated, truncated, _ = evaluation_environment.step(
                        to_numpy_action(action)
                    )
                    # Ask the environment for the raw pole angle, then wrap it
                    # to [-pi, pi] before checking if it is near upright.
                    pole_angle = wrap(evaluation_environment.get_raw_pole_angle())
                    # Save whether this step counts as upright for evaluation.
                    upright_history.append(float(abs(pole_angle) < EVALUATION_UPRIGHT_ANGLE))
                    if terminated or truncated:
                        break
                # Score only the final 200 steps. This rewards policies that
                # not only swing up, but also keep holding near upright.
                final_window = upright_history[-200:]
                evaluation_scores.append(float(np.mean(final_window)) if final_window else 0.0)
        finally:
            # Always restore the previous train/eval mode, even if evaluation
            # exits early or raises an error.
            network.train(was_in_training_mode)
        # Return the average upright-holding score across evaluation episodes.
        return float(np.mean(evaluation_scores))

    environment.reset(pole_angle=sample_start_angle(completed_control_steps))
    observation = environment.get_observation()
    print(
        f"cart-pole PPO force±{environment.force_limit:.0f}N "
        f"control={CONTROL_TIMESTEP:.3f}s "
        f"steps={total_timesteps} device={selected_device}"
    )

    while completed_control_steps < total_timesteps:
        observation_buffer: list[np.ndarray] = []
        raw_action_buffer: list[np.ndarray] = []
        log_probability_buffer: list[float] = []
        reward_buffer: list[float] = []
        termination_buffer: list[float] = []
        value_buffer: list[float] = []
        next_value_buffer: list[float] = []

        for _ in range(ROLLOUT_STEPS): # 2048 loop
            # Convert the current NumPy observation from the environment into a
            # batch-1 Torch tensor on the selected training device. The network
            # expects a batch dimension, so one state becomes shape (1, features).
            # This is the current state s_t. The actor uses it to choose the
            # action, and the critic uses it to estimate V(s_t).
            # Sample: observation shape (5,) -> observation_as_tensor shape (1, 5).
            observation_as_tensor = observation.to_tensor(selected_device)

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
                # Sample output shapes/values:
                # action=[[0.35]], 
                # raw_action=[[0.37]],
                # log_probability=[-0.82], 
                # value_estimate=[12.4]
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
            # Sample:
            # action=tensor([[0.35]]) -> to_numpy_action(action)=array([0.35])
            # next_observation=array([0.02, 0.10, 0.95, 0.31, -0.20])
            # reward=1.72, 
            # terminated=False, 
            # truncated=False
            # The final "_" ignores info, for example {"upright": 1.0}.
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
                # This is the next state s_{t+1}. The actor does not choose a new
                # rollout action from it here; the critic only estimates
                # V(s_{t+1}) so GAE can estimate future reward.
                # Sample: next_observation shape (5,) ->
                # next_observation_as_tensor shape (1, 5).
                next_observation_as_tensor = next_observation.to_tensor(selected_device)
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
            observation_buffer.append(np.asarray(observation, dtype=np.float32))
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
            # TRACKING: accumulate reward only for reporting, not for PPO update.
            current_episode_reward += reward
            # Count one control step. One control step may contain multiple
            # MuJoCo physics substeps inside environment.step().
            completed_control_steps += 1

            if episode_finished:
                # Record where the episode ended and how much reward it earned.
                # TRACKING: used for terminal average reward logging.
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
                # TRACKING: reset the reporting-only episode reward counter.
                current_episode_reward = 0.0
                # Reset with the curriculum start angle for the current training
                # stage: early training starts near upright, then widens, then
                # eventually starts hanging downward.
                environment.reset(pole_angle=sample_start_angle(completed_control_steps))
                # reset() changes the MuJoCo state; get_observation() reads the
                # new starting observation for the next episode.
                observation = environment.get_observation().get_value()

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
        # Tiny sample from the example in gae.py:
        # reward=[1.0, 1.0], value=[0.5, 0.5] can return
        # advantage_batch=[1.46525, 0.5] and return_batch=[1.96525, 1.0].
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
            # If this evaluation is the best so far, save the checkpoint and
            # remember these weights so they can be restored at the end.
            if evaluation_score > best_evaluation_score:
                best_evaluation_score = evaluation_score
                best_network_weights = copy.deepcopy(network.state_dict())
                save_checkpoint(checkpoint_path, network)
                print(
                    f"best_policy_updated total_steps={completed_control_steps} "
                    f"evaluation_score={best_evaluation_score:.3f} path={checkpoint_path}"
                )

    network.load_state_dict(best_network_weights)
    save_checkpoint(checkpoint_path, network)
    print(f"best_policy_restored evaluation_score={best_evaluation_score:.3f}")
    print(f"checkpoint_saved total_steps={completed_control_steps} path={checkpoint_path}")
    environment.close()
    evaluation_environment.close()
    return network
