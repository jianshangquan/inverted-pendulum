"""Train a cart-pole inverted pendulum with PPO.

The scene is 3d-model/cartpole.xml. The cart-pole lives in env.py, the network
in policy.py, and playback in play.py. Episodes start leaned over, up to about
40 degrees, and the policy learns a cart force that catches the pole and holds
it there. The episode ends if the pole falls past about 57 degrees or the cart
leaves the rail.

The checkpoint is src/cartpole.pt. Training prints to the terminal. Playback
opens the MuJoCo viewer:

    python3 src/train.py
    mjpython src/train.py --watch
    python3 src/train.py --check

On macOS the viewer has to be started with mjpython, not python3.
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
import torch
from torch import nn

from env import CONTROL_DT, ROOT, CartPoleEnv
from play import check_policy, play, preview_policy, rollout_policy, upright_fraction
from policy import ActorCritic, load_policy, normalize, save_checkpoint


def _running_stats_update(mean, var, count, batch):
    batch_mean = batch.mean(axis=0)
    batch_var = batch.var(axis=0)
    batch_count = batch.shape[0]
    delta = batch_mean - mean
    total = count + batch_count
    new_mean = mean + delta * batch_count / total
    m_a = var * count
    m_b = batch_var * batch_count
    m2 = m_a + m_b + delta**2 * count * batch_count / total
    return new_mean, m2 / total, total


def train(steps: int, save_path: Path, seed: int, resume: Path | None):
    env = CartPoleEnv(seed=seed)
    eval_env = CartPoleEnv(seed=seed + 1)
    torch.manual_seed(seed)
    device = torch.device("cpu")
    net = ActorCritic(env.obs_dim, env.act_dim).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=3e-4)

    obs_mean = np.zeros(env.obs_dim, dtype=np.float64)
    obs_var = np.ones(env.obs_dim, dtype=np.float64)
    obs_count = 1e-4
    if resume is not None:
        saved_net, obs_mean, obs_var = load_policy(resume)
        net.load_state_dict(saved_net.state_dict())
        obs_count = 1e6
        net.train()

    rollout = 4096
    gamma = 0.995
    lam = 0.95
    epochs = 4
    minibatch = 256
    clip = 0.2
    entropy_coef = 0.001

    obs = env.reset()
    written = 0
    episode_return = 0.0
    episode_length = 0
    finished_returns = []
    update = 0
    best = None

    print(
        f"cart-pole PPO  obs {env.obs_dim}  force ±{env.force:.0f} N  "
        f"control {CONTROL_DT:.3f} s  steps {steps}"
    )

    while written < steps:
        n = min(rollout, steps - written)
        raw_buf = np.zeros((n, env.obs_dim), dtype=np.float64)
        obs_buf = np.zeros((n, env.obs_dim), dtype=np.float32)
        act_buf = np.zeros((n, env.act_dim), dtype=np.float32)
        logp_buf = np.zeros(n, dtype=np.float32)
        rew_buf = np.zeros(n, dtype=np.float32)
        val_buf = np.zeros(n, dtype=np.float32)
        next_val_buf = np.zeros(n, dtype=np.float32)
        done_buf = np.zeros(n, dtype=np.float32)
        upright_buf = np.zeros(n, dtype=np.float32)

        for t in range(n):
            raw_buf[t] = obs
            normed = normalize(obs, obs_mean, obs_var)
            obs_tensor = torch.as_tensor(normed, device=device).unsqueeze(0)
            with torch.no_grad():
                mean, value = net.forward(obs_tensor)
                dist = net._dist(mean)
                raw = dist.sample()
                log_prob = dist.log_prob(raw).sum(-1)
            raw_action = raw.squeeze(0).cpu().numpy()
            applied = np.clip(raw_action, -1.0, 1.0)
            next_obs, reward, terminated, truncated, info = env.step(applied)
            with torch.no_grad():
                if terminated:
                    next_value = 0.0
                else:
                    next_normed = normalize(next_obs, obs_mean, obs_var)
                    next_tensor = torch.as_tensor(next_normed, device=device).unsqueeze(0)
                    next_value = float(net.forward(next_tensor)[1].item())

            obs_buf[t] = normed
            act_buf[t] = raw_action
            logp_buf[t] = float(log_prob.item())
            rew_buf[t] = reward
            val_buf[t] = float(value.item())
            next_val_buf[t] = next_value
            done_buf[t] = float(terminated)
            upright_buf[t] = info["upright"]

            episode_return += reward
            episode_length += 1
            if terminated or truncated:
                finished_returns.append((episode_return, episode_length))
                episode_return = 0.0
                episode_length = 0
                obs = env.reset()
            else:
                obs = next_obs

        obs_mean, obs_var, obs_count = _running_stats_update(
            obs_mean, obs_var, obs_count, raw_buf
        )
        advantages = np.zeros(n, dtype=np.float32)
        last_gae = 0.0
        for t in range(n - 1, -1, -1):
            delta = rew_buf[t] + gamma * next_val_buf[t] - val_buf[t]
            last_gae = delta + gamma * lam * (1.0 - done_buf[t]) * last_gae
            advantages[t] = last_gae
        returns = advantages + val_buf
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        obs_t = torch.as_tensor(obs_buf, device=device)
        act_t = torch.as_tensor(act_buf, device=device)
        old_logp = torch.as_tensor(logp_buf, device=device)
        adv_t = torch.as_tensor(advantages, device=device)
        ret_t = torch.as_tensor(returns, device=device)

        for _ in range(epochs):
            order = torch.randperm(n)
            for start in range(0, n, minibatch):
                idx = order[start : start + minibatch]
                new_logp, entropy, value = net.evaluate(obs_t[idx], act_t[idx])
                ratio = (new_logp - old_logp[idx]).exp()
                surrogate = torch.min(ratio * adv_t[idx], ratio.clamp(1.0 - clip, 1.0 + clip) * adv_t[idx])
                value_loss = (value - ret_t[idx]).pow(2).mean()
                loss = -surrogate.mean() + 0.5 * value_loss - entropy_coef * entropy.mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                optimizer.step()

        written += n
        update += 1
        if finished_returns:
            recent = finished_returns[-20:]
            mean_return = sum(item[0] for item in recent) / len(recent)
            mean_length = sum(item[1] for item in recent) / len(recent)
        else:
            mean_return = episode_return
            mean_length = float(episode_length)
        std = float(net.log_std.clamp(-2.5, 0.5).exp().mean().item())
        print(
            f"update {update:4d}  steps {written:7d}  "
            f"return {mean_return:7.2f}  length {mean_length:6.1f}  "
            f"upright {upright_buf.mean():.2f}  std {std:.2f}"
        )

        if update % 10 == 0:
            save_checkpoint(save_path, net, obs_mean, obs_var, env.obs_dim, env.act_dim)
            print(f"saved {save_path}")
            lean, _, lean_end = rollout_policy(eval_env, net, obs_mean, obs_var, np.deg2rad(20.0), 8.0)
            wide, _, wide_end = rollout_policy(eval_env, net, obs_mean, obs_var, np.deg2rad(40.0), 8.0)
            score = 0.5 * upright_fraction(lean) + 0.5 * upright_fraction(wide)
            print(
                f"eval    update {update:4d}  "
                f"20 deg {upright_fraction(lean):.2f} ({np.rad2deg(lean[-1]) if lean.size else float('nan'):+.1f}, end {lean_end})  "
                f"40 deg {upright_fraction(wide):.2f} ({np.rad2deg(wide[-1]) if wide.size else float('nan'):+.1f}, end {wide_end})"
            )
            if best is None or score > best["score"]:
                best = {
                    "score": score,
                    "net": copy.deepcopy(net.state_dict()),
                    "obs_mean": obs_mean.copy(),
                    "obs_var": obs_var.copy(),
                }
        if update % 50 == 0:
            preview_policy(net, obs_mean, obs_var, update)

    if best is not None:
        lean, _, _ = rollout_policy(eval_env, net, obs_mean, obs_var, np.deg2rad(20.0), 8.0)
        wide, _, _ = rollout_policy(eval_env, net, obs_mean, obs_var, np.deg2rad(40.0), 8.0)
        final_score = 0.5 * upright_fraction(lean) + 0.5 * upright_fraction(wide)
        if best["score"] > final_score:
            net.load_state_dict(best["net"])
            obs_mean = best["obs_mean"]
            obs_var = best["obs_var"]
            print(f"kept best eval {best['score']:.2f} over final {final_score:.2f}")
    save_checkpoint(save_path, net, obs_mean, obs_var, env.obs_dim, env.act_dim)
    print(f"saved {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Train or play a cart-pole PPO policy")
    parser.add_argument("--steps", type=int, default=200_000, help="control steps to train")
    parser.add_argument("--save", type=Path, default=ROOT / "cartpole.pt")
    parser.add_argument("--play", type=Path, default=None, help="checkpoint to run in the viewer")
    parser.add_argument("--watch", action="store_true", help="run the saved policy in the viewer")
    parser.add_argument("--check", action="store_true", help="run the saved policy with no window")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", type=Path, default=None, help="checkpoint to keep training")
    args = parser.parse_args()
    if args.watch or args.play is not None:
        play(args.save if args.play is None else args.play)
    elif args.check:
        net, mean, var = load_policy(args.save)
        raise SystemExit(0 if check_policy(net, mean, var) else 1)
    else:
        train(args.steps, args.save, args.seed, args.resume)


if __name__ == "__main__":
    main()
