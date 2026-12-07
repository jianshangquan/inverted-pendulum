# Why Use a Gaussian Distribution?

The cart-pole action is a continuous force command.

That means the action is not like:

```text
left
right
stop
```

It is a number, such as:

```text
-0.8
-0.2
0.0
0.4
1.0
```

For continuous actions, PPO often uses a Gaussian distribution. The network says:

```text
This is the action I think is best, but sample around it while learning.
```

![Gaussian policy flow](asset/why-using-gaussian-distribution.svg)

## What The Code Does

In `src/network.py`, this line gets the actor's best guess:

```python
action_mean, critic_value = self(observation)
```

`action_mean` is the center of the action distribution. It is the push the
network currently thinks is best.

Then this line gets the spread:

```python
action_standard_deviation = torch.exp(self.actor_log_std).expand_as(action_mean)
```

The standard deviation controls how much randomness the policy uses.

Then the code builds the Gaussian:

```python
action_distribution = Normal(action_mean, action_standard_deviation)
```

So the policy is not one action. It is a probability distribution over many
possible actions.

## Why Not Just Use `action_mean`?

If the agent always used only `action_mean`, it would behave almost
deterministically during training.

That is bad early in learning because the first guesses are usually poor. The
agent needs to try different pushes to discover what swings the pole up.

The Gaussian gives controlled randomness:

```text
most actions are near action_mean
some actions are farther away
very far actions are rare
```

That is better than completely random actions, because the policy can still
focus around what it currently believes is useful.

## Sampling The Action

This line samples a raw action from the Gaussian:

```python
raw_action = action_distribution.rsample()
```

Example:

```text
action_mean = 0.3
standard_deviation = 0.2
```

The sampled action might be:

```text
0.25
0.41
0.10
0.62
```

Most samples stay near `0.3`, but not all of them.

`rsample()` is used instead of `sample()` because it keeps the sampled action
connected to the network for gradient-based learning.

## Why Use `tanh` After The Gaussian?

A Gaussian can produce any number:

```text
-3.0
0.2
1.7
5.0
```

But MuJoCo expects this policy's action to stay between `-1` and `+1`.

So the code applies:

```python
squashed_action = torch.tanh(raw_action)
```

`tanh` squashes any raw number into the valid action range:

```text
raw_action = 0.0   -> tanh = 0.0
raw_action = 1.0   -> tanh is about 0.76
raw_action = 3.0   -> tanh is about 1.0
raw_action = -3.0  -> tanh is about -1.0
```

Then the environment turns that action into cart force.

## Why PPO Needs `log_prob`

PPO does not only need the action. It also needs to know how likely that action
was under the policy.

That is why the code calculates:

```python
log_probability = action_distribution.log_prob(raw_action)
```

Later, training compares the new policy and the old policy:

```python
probability_ratio = torch.exp(new_log_probabilities - minibatch_old_log_probabilities)
```

That ratio tells PPO how much the policy changed for the same action.

If an action led to a good result, PPO can make actions like it more likely. If
it led to a bad result, PPO can make actions like it less likely.

## Why Calculate Entropy?

The code also calculates:

```python
entropy = action_distribution.entropy().sum(dim=-1)
```

Entropy measures how random the policy is.

During training, PPO gives a small bonus for entropy. That helps the agent keep
exploring instead of becoming too certain too early.

## Training vs Playing

During training, the actor samples from the Gaussian:

```python
raw_action = action_distribution.rsample()
```

During deterministic playback, the actor uses only the mean:

```python
squashed_action = torch.tanh(action_mean)
```

So:

```text
training = explore with a Gaussian
playing = use the best learned action
```

That is the main reason for using a Gaussian distribution here: it gives PPO a
smooth, trainable way to explore continuous force commands.
