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
    # Big picture:
    # 1) collect many actions (rollout) without learning
    # 2) score those actions with GAE
    # 3) learn with PPO
    # 4) repeat until TOTAL_TIMESTEPS is finished

    def __init__(
        self,
        total_timesteps: int = TOTAL_TIMESTEPS,
        seed: int = SEED,
        checkpoint_path: Path = CHECKPOINT_PATH,
        initial_network: ActorCriticNetwork | None = None,
    ) -> None:
        # Make randomness more repeatable
        torch.manual_seed(seed)
        np.random.seed(seed)

        self.total_timesteps = total_timesteps
        self.checkpoint = Checkpoint(checkpoint_path)
        self.device = Device.training_device()

        # One env for training, one separate env for evaluation
        self.environment = CartPoleEnv()
        self.evaluation_environment = CartPoleEnv()

        # Create a new network, or continue from a loaded one
        if initial_network is not None:
            self.network = initial_network.to(self.device)
        else:
            self.network = ActorCriticNetwork().to(self.device)

        self.network.train()
        self.optimizer = optim.Adam(self.network.parameters(), lr=LEARNING_RATE)
        self.tracking = Tracking(self.network.state_dict())
        self.buffer_store = BufferStore()

    def sample_start_angle(self, completed_steps: int) -> float:
        # Curriculum:
        # early  -> start near upright (easy)
        # middle -> allow larger angles
        # late   -> start near hanging down (hard)

        # Phase 1: easy balance
        if completed_steps < BALANCE_TIMESTEPS:
            return float(
                np.random.uniform(-BALANCE_ANGLE_SPREAD, BALANCE_ANGLE_SPREAD)
            )

        # Phase 2: slowly widen the start angle
        if completed_steps < BALANCE_TIMESTEPS + WIDEN_TIMESTEPS:
            widening_progress = (
                completed_steps - BALANCE_TIMESTEPS
            ) / WIDEN_TIMESTEPS
            angle_spread = BALANCE_ANGLE_SPREAD + widening_progress * (
                np.pi - BALANCE_ANGLE_SPREAD
            )
            return float(np.random.uniform(-angle_spread, angle_spread))

        # Phase 3: hard swing-up from near the bottom
        noise = np.random.uniform(-DOWNWARD_ANGLE_NOISE, DOWNWARD_ANGLE_NOISE)
        return float(np.pi + noise)

    def evaluate_from_downward(self, evaluation_episode_count: int = 3) -> float:
        # Test the current policy from the hanging-down start.
        # Score = how often the pole stayed near upright near the end.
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

                    pole_angle = wrap(
                        self.evaluation_environment.get_raw_pole_angle()
                    )
                    is_upright = abs(pole_angle) < EVALUATION_UPRIGHT_ANGLE
                    upright_history.append(float(is_upright))

                    if terminated or truncated:
                        break

                # Look at the last 200 steps of the episode
                final_window = upright_history[-200:]
                if final_window:
                    evaluation_scores.append(float(np.mean(final_window)))
                else:
                    evaluation_scores.append(0.0)
        finally:
            # Always put the network back into train/eval mode correctly
            self.network.train(was_in_training_mode)

        return float(np.mean(evaluation_scores))

    def calculate_gae(
        self, batches: RolloutBatches
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # GAE answers: "Was this action better or worse than expected?"
        #
        # We walk backward through time so a late fall can still blame
        # earlier actions (with fading strength).

        advantage_batch = torch.zeros_like(batches.reward_batch)
        gae_advantage = 0.0

        step_count = len(batches.reward_batch)
        for time_index in reversed(range(step_count)):
            # 0.0 after a true fall -> block future credit
            next_state_still_counts = 1.0 - batches.termination_batch[time_index]

            # One-step surprise:
            # reward + discounted next value - current value
            temporal_difference_error = (
                batches.reward_batch[time_index]
                + GAMMA
                * batches.next_critic_value_batch[time_index]
                * next_state_still_counts
                - batches.critic_value_batch[time_index]
            )

            # Mix this surprise with later surprises
            gae_advantage = (
                temporal_difference_error
                + GAMMA * GAE_LAMBDA * next_state_still_counts * gae_advantage
            )
            advantage_batch[time_index] = gae_advantage

        # Critic target: return = advantage + V(s)
        return_batch = advantage_batch + batches.critic_value_batch
        return advantage_batch, return_batch

    def ppo_update(
        self,
        batches: RolloutBatches,
        advantage_batch: torch.Tensor,
        return_batch: torch.Tensor,
    ) -> None:
        # Learn from the collected rollout.
        # We shuffle samples and update many small minibatches.

        total_sample_count = len(batches.observation_batch)

        for _ in range(UPDATE_EPOCHS):
            # Random order of sample indexes
            shuffled_sample_order = torch.randperm(
                total_sample_count,
                device=batches.observation_batch.device,
            )

            for minibatch_start in range(0, total_sample_count, MINIBATCH_SIZE):
                minibatch_indices = shuffled_sample_order[
                    minibatch_start : minibatch_start + MINIBATCH_SIZE
                ]

                # Gather matching pieces for this minibatch
                minibatch_observations = batches.observation_batch[minibatch_indices]
                minibatch_raw_actions = batches.raw_action_batch[minibatch_indices]
                minibatch_old_log_probabilities = batches.log_probability_batch[
                    minibatch_indices
                ]
                minibatch_advantages = advantage_batch[minibatch_indices]
                minibatch_returns = return_batch[minibatch_indices]

                # Re-score the old actions under the current policy
                _, _, new_log_probabilities, entropy, new_values = (
                    self.network.predict_action_and_critic_value(
                        minibatch_observations,
                        minibatch_raw_actions,
                    )
                )

                # ratio = pi_new / pi_old
                # In log space: exp(log_new - log_old)
                probability_ratio = torch.exp(
                    new_log_probabilities - minibatch_old_log_probabilities
                )

                # Normalize advantages inside this minibatch
                advantage_mean = minibatch_advantages.mean()
                advantage_std = minibatch_advantages.std(unbiased=False)
                minibatch_advantages = (minibatch_advantages - advantage_mean) / (
                    advantage_std + 1e-8
                )

                # PPO clipped objective
                unclipped_policy_objective = (
                    probability_ratio * minibatch_advantages
                )
                clipped_probability_ratio = torch.clamp(
                    probability_ratio,
                    1.0 - CLIP_EPSILON,
                    1.0 + CLIP_EPSILON,
                )
                clipped_policy_objective = (
                    clipped_probability_ratio * minibatch_advantages
                )

                # Actor wants to maximize the conservative objective.
                # Because Adam minimizes, we take the negative.
                actor_loss = -torch.minimum(
                    unclipped_policy_objective,
                    clipped_policy_objective,
                ).mean()

                # Critic should match the GAE return targets
                value_error = minibatch_returns - new_values
                critic_loss = VALUE_COEFFICIENT * value_error.pow(2).mean()

                # Keep a little randomness for exploration
                entropy_bonus = entropy.mean()

                total_loss = (
                    actor_loss
                    + critic_loss
                    - ENTROPY_COEFFICIENT * entropy_bonus
                )

                # Standard PyTorch update step
                self.optimizer.zero_grad()
                total_loss.backward()
                nn.utils.clip_grad_norm_(
                    self.network.parameters(), MAX_GRAD_NORM
                )
                self.optimizer.step()

    def run(self) -> ActorCriticNetwork:
        # Main training loop.

        # Start the first episode
        start_angle = self.sample_start_angle(
            self.tracking.get_completed_control_steps()
        )
        self.environment.reset(pole_angle=start_angle)
        observation: ObservationValue = self.environment.get_observation()

        print(
            f"cart-pole PPO force±{self.environment.force_limit:.0f}N "
            f"control={CONTROL_TIMESTEP:.3f}s "
            f"steps={self.total_timesteps} device={self.device}"
        )

        while self.tracking.get_completed_control_steps() < self.total_timesteps:
            # --------------------------------------------
            # Phase A: collect one rollout (no learning)
            # --------------------------------------------
            self.buffer_store.clear()

            for _ in range(ROLLOUT_STEPS):
                observation_as_tensor = observation.to_tensor(self.device)

                # Predict action + critic value (no gradients yet)
                with torch.no_grad():
                    (
                        squashed_action,
                        raw_action,
                        log_probability,
                        _entropy,
                        critic_value,
                    ) = self.network.predict_action_and_critic_value(
                        observation_as_tensor
                    )

                # Move the simulator one control step
                force_command = self.environment.apply_action(
                    to_numpy_action(squashed_action)
                )
                next_observation = self.environment.get_observation()
                reward, _ = self.environment.calculate_score_of_given_observation(
                    next_observation,
                    force_command,
                )
                terminated = self.environment.is_terminated(next_observation)
                truncated = self.environment.is_truncated()
                episode_finished = terminated or truncated

                # Next-state critic value for GAE
                if terminated:
                    next_critic_value = 0.0
                else:
                    next_observation_as_tensor = next_observation.to_tensor(
                        self.device
                    )
                    with torch.no_grad():
                        next_critic_value = float(
                            self.network.predict_critic_value(
                                next_observation_as_tensor
                            ).item()
                        )

                # Store this transition
                self.buffer_store.append(
                    observation=np.asarray(observation, dtype=np.float32),
                    raw_action=raw_action.cpu().numpy()[0],
                    log_probability=float(log_probability.item()),
                    reward=reward,
                    terminated=terminated,
                    critic_value=float(critic_value.item()),
                    next_critic_value=next_critic_value,
                )

                # Move time forward
                observation = next_observation
                self.tracking.add_step_reward(reward)
                self.tracking.set_completed_control_steps(
                    self.tracking.get_completed_control_steps() + 1
                )

                # Episode ended -> reset with curriculum start angle
                if episode_finished:
                    episode_reward = self.tracking.get_current_episode_reward()
                    average_recent_reward = self.tracking.finish_episode()
                    print(
                        f"step={self.tracking.get_completed_control_steps()} "
                        f"episode_reward={episode_reward:.2f} "
                        f"average_reward={average_recent_reward:.2f}"
                    )

                    start_angle = self.sample_start_angle(
                        self.tracking.get_completed_control_steps()
                    )
                    self.environment.reset(pole_angle=start_angle)
                    observation = self.environment.get_observation()

                # Stop early if the training budget is finished
                if (
                    self.tracking.get_completed_control_steps()
                    >= self.total_timesteps
                ):
                    break

            # --------------------------------------------
            # Phase B: learn from the rollout
            # --------------------------------------------
            batches = self.buffer_store.to_batches(self.device)
            advantage_batch, return_batch = self.calculate_gae(batches)
            self.ppo_update(batches, advantage_batch, return_batch)
            self.tracking.mark_ppo_update()

            print(
                "ppo_update_completed "
                f"total_steps={self.tracking.get_completed_control_steps()}"
            )

            # --------------------------------------------
            # Phase C: occasional evaluation + checkpoint
            # --------------------------------------------
            if self.tracking.should_evaluate(
                EVALUATION_INTERVAL, self.total_timesteps
            ):
                evaluation_score = self.evaluate_from_downward()
                print(
                    "evaluation_from_downward "
                    f"total_steps={self.tracking.get_completed_control_steps()} "
                    f"score={evaluation_score:.3f}"
                )

                improved = self.tracking.update_best_if_improved(
                    evaluation_score,
                    self.network.state_dict(),
                )
                if improved:
                    self.checkpoint.save(self.network)
                    print(
                        "best_policy_updated "
                        f"total_steps={self.tracking.get_completed_control_steps()} "
                        f"evaluation_score={self.tracking.get_best_evaluation_score():.3f} "
                        f"path={self.checkpoint.checkpoint_path}"
                    )

        # Restore and save the best policy we found
        self.network.load_state_dict(self.tracking.get_best_network_weights())
        self.checkpoint.save(self.network)
        print(
            "best_policy_restored "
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
