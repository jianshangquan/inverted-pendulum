"""Train a cart-pole inverted pendulum with PPO.

The scene is 3d-model/cartpole.xml. The pole is hinged to a cart on a rail.
Upright is unstable. Episodes start leaned over, up to about 40 degrees, and
the policy learns a cart force that catches the pole and holds it there. The
episode ends if the pole falls past about 57 degrees or the cart leaves the rail.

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
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
XML = ROOT.parent / "3d-model" / "cartpole.xml"

PHYSICS_DT = 0.002
CONTROL_DT = 0.02
SUBSTEPS = int(round(CONTROL_DT / PHYSICS_DT))
MAX_EPISODE_STEPS = 500  # 10 seconds

# Observation: cart position, cart velocity, sin(pole), cos(pole), pole rate.
# Pole angle is 0 upright and positive when the pole leans toward +x.
OBS_DIM = 5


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


def wrap(angle: float) -> float:
    return float((angle + np.pi) % (2 * np.pi) - np.pi)


class ActorCritic(nn.Module):
    """Separate actor and critic so the value scale does not drown the policy."""

    def __init__(self, obs_dim: int, act_dim: int):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.ELU(),
            nn.Linear(128, 128),
            nn.ELU(),
            nn.Linear(128, act_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.ELU(),
            nn.Linear(128, 128),
            nn.ELU(),
            nn.Linear(128, 1),
        )
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.8))

    def forward(self, obs: torch.Tensor):
        return self.actor(obs), self.critic(obs).squeeze(-1)

    def _dist(self, mean: torch.Tensor):
        std = self.log_std.clamp(-2.5, 0.5).exp()
        return torch.distributions.Normal(mean, std)

    def evaluate(self, obs: torch.Tensor, action: torch.Tensor):
        mean, value = self.forward(obs)
        dist = self._dist(mean)
        log_prob = dist.log_prob(action).sum(-1)
        entropy = dist.entropy().sum(-1)
        return log_prob, entropy, value


class CartPoleEnv:
    """One cart-pole. Action is a force command in [-1, 1]."""

    def __init__(self, xml_path: Path = XML, seed: int = 0):
        self.m = mujoco.MjModel.from_xml_path(str(xml_path))
        self.d = mujoco.MjData(self.m)
        if abs(float(self.m.opt.timestep) - PHYSICS_DT) > 1e-9:
            raise RuntimeError(f"model timestep is {self.m.opt.timestep}, expected {PHYSICS_DT}")
        if self.m.nu != 1:
            raise RuntimeError(f"expected 1 actuator, model has {self.m.nu}")
        self.force = float(self.m.actuator_ctrlrange[0, 1])
        self.rng = np.random.default_rng(seed)
        self.obs_dim = OBS_DIM
        self.act_dim = 1
        self.step_count = 0

    def observation(self):
        angle = float(self.d.qpos[1])
        obs = np.array(
            [
                self.d.qpos[0],
                self.d.qvel[0],
                np.sin(angle),
                np.cos(angle),
                self.d.qvel[1],
            ],
            dtype=np.float32,
        )
        return obs

    def reset(self, theta: float | None = None, explore: bool = True):
        mujoco.mj_resetData(self.m, self.d)
        if theta is None:
            theta = float(self.rng.uniform(-0.7, 0.7))
        if explore:
            self.d.qpos[0] = float(self.rng.uniform(-0.2, 0.2))
            self.d.qvel[:] = self.rng.uniform(-0.15, 0.15, size=2)
        else:
            self.d.qpos[0] = 0.0
            self.d.qvel[:] = 0.0
        self.d.qpos[1] = float(theta)
        self.step_count = 0
        mujoco.mj_forward(self.m, self.d)
        return self.observation()

    def step(self, action, perturb=None):
        command = float(np.clip(np.asarray(action, dtype=np.float64).reshape(-1)[0], -1.0, 1.0))
        self.d.ctrl[0] = command * self.force
        for _ in range(SUBSTEPS):
            if perturb is not None:
                self.d.xfrc_applied[:] = 0.0
                mujoco.mjv_applyPerturbPose(self.m, self.d, perturb, 0)
                mujoco.mjv_applyPerturbForce(self.m, self.d, perturb)
            mujoco.mj_step(self.m, self.d)
        self.step_count += 1

        angle = wrap(float(self.d.qpos[1]))
        cart = float(self.d.qpos[0])
        omega = float(self.d.qvel[1])
        # height is 0 hanging and 1 upright. Still poles near the top score higher
        # than a fast swing through upright.
        upright = (np.cos(angle) + 1.0) * 0.5
        near = np.exp(-0.5 * (angle / 0.25) ** 2)
        calm = np.exp(-0.5 * (omega / 1.5) ** 2)
        reward = upright + near * calm - 0.1 * cart * cart - 0.01 * command * command

        fell = abs(angle) > 1.0
        off_rail = abs(cart) > 1.25
        timed_out = self.step_count >= MAX_EPISODE_STEPS
        if fell or off_rail:
            reward -= 1.0
        return self.observation(), float(reward), bool(fell or off_rail), bool(timed_out and not fell and not off_rail), {
            "upright": float(upright),
        }


def normalize(obs, mean, var):
    out = (np.asarray(obs, dtype=np.float64) - mean) / np.sqrt(var + 1e-8)
    return np.clip(out, -10.0, 10.0).astype(np.float32)


def deterministic_action(net, obs, mean, var):
    normed = normalize(obs, mean, var)
    with torch.no_grad():
        tensor = torch.as_tensor(normed).unsqueeze(0)
        action = net.forward(tensor)[0].squeeze(0).clamp(-1.0, 1.0).numpy()
    return action


def rollout_policy(env, net, mean, var, theta: float, seconds: float):
    """Mean-action episode from a fixed pole angle. Returns wrapped angles."""
    obs = env.reset(theta=theta, explore=False)
    steps = int(round(seconds / CONTROL_DT))
    angles = []
    carts = []
    off_rail = False
    was_training = net.training
    net.eval()
    try:
        for _ in range(steps):
            obs, _, terminated, truncated, _ = env.step(deterministic_action(net, obs, mean, var))
            angles.append(wrap(float(env.d.qpos[1])))
            carts.append(float(env.d.qpos[0]))
            if terminated or truncated:
                off_rail = bool(terminated)
                break
    finally:
        net.train(was_training)
    return np.asarray(angles), np.asarray(carts), off_rail


def upright_fraction(angles: np.ndarray, last_seconds: float | None = None) -> float:
    if angles.size == 0:
        return 0.0
    if last_seconds is not None:
        count = int(round(last_seconds / CONTROL_DT))
        angles = angles[-count:]
    return float(np.mean(np.abs(angles) < np.deg2rad(15.0)))


def describe_rollout(name: str, angles: np.ndarray, carts: np.ndarray, ended: bool, tail: float | None):
    final_angle = np.rad2deg(angles[-1]) if angles.size else float("nan")
    final_cart = carts[-1] if carts.size else float("nan")
    held = upright_fraction(angles, tail)
    span = "tail" if tail is not None else "full"
    print(
        f"{name}: {span} upright {held:.2f}  "
        f"final {final_angle:+.1f} deg  cart {final_cart:+.3f} m  "
        f"ended {ended}"
    )
    return held, final_angle, final_cart, ended


def check_policy(net, mean, var) -> bool:
    """Recover from a lean and finish upright, without leaving the rail."""
    env = CartPoleEnv(seed=1)
    ok = True
    for degrees in (20.0, -20.0, 40.0):
        angles, carts, ended = rollout_policy(env, net, mean, var, np.deg2rad(degrees), 8.0)
        held, final_angle, final_cart, ended = describe_rollout(
            f"balance {degrees:+.0f} deg", angles, carts, ended, None
        )
        if ended or held < 0.65 or abs(final_angle) > 12.0 or abs(final_cart) > 0.35:
            ok = False
    print(f"check: {'ok' if ok else 'failed'}")
    return ok


def save_checkpoint(path: Path, net, obs_mean, obs_var, obs_dim, act_dim):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "net": net.state_dict(),
            "obs_mean": obs_mean,
            "obs_var": obs_var,
            "obs_dim": obs_dim,
            "act_dim": act_dim,
        },
        path,
    )


def load_policy(checkpoint: Path):
    checkpoint = Path(checkpoint).expanduser().resolve()
    if not checkpoint.is_file():
        raise SystemExit(f"no checkpoint at {checkpoint} — train first, then watch")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    net = ActorCritic(int(saved["obs_dim"]), int(saved["act_dim"]))
    net.load_state_dict(saved["net"])
    net.eval()
    print(f"loaded {checkpoint}")
    return net, np.asarray(saved["obs_mean"], dtype=np.float64), np.asarray(saved["obs_var"], dtype=np.float64)


def _viewer_available():
    return Path(sys.executable).name.startswith("mjpython")


def preview_policy(net, obs_mean, obs_var, update: int):
    """Show the current policy for one lean recovery, then return to training."""
    if not _viewer_available():
        return
    import mujoco.viewer

    env = CartPoleEnv(seed=10_000 + update)
    obs = env.reset(theta=np.deg2rad(20.0), explore=False)
    net.eval()
    print(f"viewer  update {update}  (one episode, then training resumes)")
    try:
        with mujoco.viewer.launch_passive(env.m, env.d) as viewer:
            viewer.cam.azimuth = 90
            viewer.cam.elevation = -8
            viewer.cam.distance = 3.6
            viewer.cam.lookat[:] = [0.0, 0.0, 0.7]
            while viewer.is_running():
                started = time.time()
                obs, _, terminated, truncated, _ = env.step(
                    deterministic_action(net, obs, obs_mean, obs_var)
                )
                viewer.sync()
                if terminated or truncated:
                    break
                remaining = CONTROL_DT - (time.time() - started)
                if remaining > 0:
                    time.sleep(remaining)
    except Exception as exc:
        print(exc)
        print("Start training with: mjpython src/train.py")
    finally:
        net.train()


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


def play(checkpoint: Path):
    """Open the MuJoCo window and run the policy stored in checkpoint.

    Double-click the pole, then Ctrl-right-drag to pull it. The policy keeps
    running, including after the pole is tipped over.
    """
    import mujoco.viewer

    net, mean, var = load_policy(checkpoint)
    env = CartPoleEnv(seed=0)
    demos = (np.deg2rad(20.0), np.deg2rad(-30.0), np.deg2rad(40.0))
    demo = 0
    obs = env.reset(theta=demos[demo], explore=False)
    print("Drag the pole: double-click it, then Ctrl-right-drag.")
    with mujoco.viewer.launch_passive(env.m, env.d) as viewer:
        viewer.cam.azimuth = 90
        viewer.cam.elevation = -8
        viewer.cam.distance = 3.6
        viewer.cam.lookat[:] = [0.0, 0.0, 0.7]
        next_log = 0.0
        while viewer.is_running():
            started = time.time()
            with viewer.lock():
                dragging = int(viewer.perturb.active) != 0
                obs, _, _, truncated, _ = env.step(
                    deterministic_action(net, obs, mean, var),
                    perturb=viewer.perturb,
                )
            viewer.sync()
            angle = wrap(float(env.d.qpos[1]))
            if env.d.time >= next_log:
                print(
                    f"t={env.d.time:5.2f}s  theta={np.rad2deg(angle):+7.2f} deg  "
                    f"cart={env.d.qpos[0]:+6.3f} m  force={env.d.ctrl[0]:+6.2f} N"
                )
                next_log += 0.5
            # A settled pole cycles to the next lean. A drag, or a pole you
            # pulled over, is left where it is so the policy can answer it.
            if truncated and not dragging and abs(angle) < np.deg2rad(25.0):
                demo = (demo + 1) % len(demos)
                with viewer.lock():
                    obs = env.reset(theta=demos[demo], explore=False)
                next_log = 0.0
                viewer.sync()
            remaining = CONTROL_DT - (time.time() - started)
            if remaining > 0:
                time.sleep(remaining)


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
