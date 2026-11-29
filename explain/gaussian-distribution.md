# Gaussian Distribution

A Gaussian distribution is also called a Normal distribution or a bell curve.

It describes random values where numbers near the center are more likely, and
numbers far from the center are less likely.

![Gaussian distribution diagram](asset/gaussian-distribution.svg)

## Two Important Numbers

A Gaussian distribution is controlled by two numbers:

```text
mean
standard deviation
```

The mean is the center. It is the most likely value.

The standard deviation controls the spread. A small standard deviation makes the
curve narrow. A large standard deviation makes the curve wide.

Example:

```text
Normal(mean=0.0, std=0.2)
```

Most samples will be close to `0.0`, such as `-0.1`, `0.05`, or `0.2`.

```text
Normal(mean=0.0, std=1.0)
```

Samples can be much wider, such as `-0.8`, `0.3`, or `1.2`.

## In This Project

In `src/network.py`, the policy creates a Gaussian distribution for the action:

```python
action_distribution = Normal(action_mean, action_standard_deviation)
```

Here:

```text
action_mean = the push the network thinks is best
action_standard_deviation = how much random exploration to add
```

Then the policy samples from that distribution:

```python
raw_action = action_distribution.rsample()
```

So the agent does not always choose the exact same push. It usually chooses a
push near `action_mean`, but sometimes it tries a stronger or weaker push.

That randomness is useful during training. If the agent only did the same action
every time, it might never discover a better swing-up movement.

## Simple Action Example

Suppose the network predicts:

```text
action_mean = 0.4
standard_deviation = 0.2
```

Then the Gaussian says:

```text
0.4 is very likely
0.3 or 0.5 are also likely
0.0 or 0.8 are possible but less likely
-1.0 or 1.5 are very unlikely
```

After sampling, the code applies `tanh`:

```python
squashed_action = torch.tanh(raw_action)
```

The Gaussian sample can be any number, but MuJoCo expects the action to stay
between `-1` and `+1`. `tanh` squashes the raw action into that range.

## Why PPO Needs This

PPO needs to know how likely an action was under the policy.

That is why the code calculates:

```python
log_probability = action_distribution.log_prob(raw_action)
```

If a sampled push worked well, PPO can make similar pushes more likely in the
future. If it worked badly, PPO can make similar pushes less likely.

So the Gaussian distribution is the policy's way of saying:

```text
I think this action is best, but I will explore nearby actions too.
```
