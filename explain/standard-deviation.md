# Standard Deviation

Standard deviation tells you how spread out numbers are from the average.

If the standard deviation is small, most numbers stay close to the average.
If the standard deviation is large, the numbers are more spread out.

![Bell curve showing mean and one standard deviation](asset/standard-deviation-bell-curve.svg)

## Simple Example

Imagine two groups of cart force commands:

```text
Group A: -0.1, 0.0, 0.1
Group B: -0.9, 0.0, 0.9
```

Both groups have the same average: `0.0`.

But Group A has a small standard deviation because the values are close to
`0.0`. Group B has a large standard deviation because the values are far away
from `0.0`.

So standard deviation is not about where the center is. It is about how wide the
values are around the center.

## In This Project

In `src/network.py`, the actor predicts the average action:

```python
action_mean = self.actor_mean(shared_features)
```

Then it uses a standard deviation:

```python
action_standard_deviation = torch.exp(self.actor_log_std).expand_as(action_mean)
```

Together, they create a Normal distribution:

```python
action_distribution = Normal(action_mean, action_standard_deviation)
```

That means the policy does not always choose exactly `action_mean`. It samples
near that mean.

- Small standard deviation: the agent mostly repeats the same push.
- Large standard deviation: the agent tries more different pushes.

This is useful for learning. At the beginning, the agent needs some randomness
so it can explore. During training, PPO learns which sampled pushes are better.

## Why `log_std`?

The code stores `actor_log_std`, not the standard deviation directly:

```python
self.actor_log_std = nn.Parameter(torch.full((ACTION_SIZE,), INITIAL_LOG_STD))
```

Then it converts it with `torch.exp(...)`.

This keeps the standard deviation positive. A standard deviation cannot be
negative, but `log_std` can be any number.

Example:

```text
log_std = -1.0
std = exp(-1.0)
std = 0.3679
```

So with `INITIAL_LOG_STD = -1.0`, the first policy has moderate noise. It does
not push completely randomly, but it still explores around the mean action.
