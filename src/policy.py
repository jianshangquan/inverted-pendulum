"""Actor-critic network and the checkpoint saved as src/cartpole.pt."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn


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


def normalize(obs, mean, var):
    out = (np.asarray(obs, dtype=np.float64) - mean) / np.sqrt(var + 1e-8)
    return np.clip(out, -10.0, 10.0).astype(np.float32)


def deterministic_action(net, obs, mean, var):
    normed = normalize(obs, mean, var)
    with torch.no_grad():
        tensor = torch.as_tensor(normed).unsqueeze(0)
        action = net.forward(tensor)[0].squeeze(0).clamp(-1.0, 1.0).numpy()
    return action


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
