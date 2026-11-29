from __future__ import annotations

from pathlib import Path

import numpy as np

from config import TRAINING_PLOT_PATH


def save_training_plot(
    episode_steps: list[int],
    episode_rewards: list[float],
    evaluation_steps: list[int],
    evaluation_scores: list[float],
    plot_path: Path = TRAINING_PLOT_PATH,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_path.parent.mkdir(parents=True, exist_ok=True)
    figure, reward_axis = plt.subplots(figsize=(10, 6))

    if episode_steps:
        reward_axis.plot(
            episode_steps,
            episode_rewards,
            color="tab:blue",
            alpha=0.25,
            label="episode reward",
        )
        recent_average_rewards = [
            float(np.mean(episode_rewards[max(0, reward_index - 19) : reward_index + 1]))
            for reward_index in range(len(episode_rewards))
        ]
        reward_axis.plot(
            episode_steps,
            recent_average_rewards,
            color="tab:blue",
            linewidth=2,
            label="20-episode average reward",
        )

    reward_axis.set_xlabel("control steps")
    reward_axis.set_ylabel("episode reward")
    reward_axis.grid(True, alpha=0.3)

    lines, labels = reward_axis.get_legend_handles_labels()
    if evaluation_steps:
        evaluation_axis = reward_axis.twinx()
        evaluation_axis.plot(
            evaluation_steps,
            evaluation_scores,
            color="tab:orange",
            marker="o",
            linewidth=2,
            label="downward evaluation score",
        )
        evaluation_axis.set_ylabel("evaluation score")
        evaluation_axis.set_ylim(-0.05, 1.05)
        more_lines, more_labels = evaluation_axis.get_legend_handles_labels()
        lines += more_lines
        labels += more_labels

    if lines:
        reward_axis.legend(lines, labels, loc="best")

    figure.suptitle("Cart-pole PPO training progress")
    figure.tight_layout()
    figure.savefig(plot_path, dpi=150)
    plt.close(figure)
