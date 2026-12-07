# How The Training Works

![PPO cart-pole training flow](asset/how-it-work-flow.svg)

Your understanding is close:

```text
model predicts mean
use mean + standard deviation
create Normal distribution
sample random action
run the action in MuJoCo
repeat many times
use GAE
update the model with PPO
```

But there are two important corrections:

```text
1. The rollout length is 2048, not 4096.
2. GAE does not calculate reward_batch.
   reward_batch is already collected from the environment.
   GAE calculates advantage_batch and return_batch.
```

## 1. The Model Reads The Current State

At each training step, the environment gives an observation:

```text
observation = [
    cart position,
    cart velocity,
    sin(pole angle),
    cos(pole angle),
    pole angular velocity,
]
```

Example:

```text
observation = [0.02, 0.10, 0.95, 0.31, -0.20]
```

The code converts it into a tensor:

```text
shape (5,) -> shape (1, 5)
```

The leading `1` means "one example in the batch".

## 2. The Actor Predicts The Mean

The actor network predicts:

```text
action_mean
```

Example:

```text
action_mean = [[0.30]]
```

This means:

```text
The model currently thinks a push around 0.30 is good.
```

## 3. The Policy Uses Standard Deviation

The policy also has a learned standard deviation.

Important:

```text
In this code, standard deviation is not predicted from the state.
It is a learned parameter shared across states.
```

Example:

```text
action_standard_deviation = [[0.36]]
```

## 4. Mean + Standard Deviation Create A Normal Distribution

The policy creates:

```python
Normal(action_mean, action_standard_deviation)
```

Example:

```text
Normal(mean=0.30, std=0.36)
```

This distribution says:

```text
actions near 0.30 are more likely
actions far from 0.30 are less likely
```

## 5. The Policy Samples A Random Raw Action

During training, the actor samples from the Normal distribution:

```text
raw_action = [[0.37]]
```

This randomness is useful because the agent must explore.

Then the code applies `tanh`:

```text
action = tanh(raw_action)
```

Example:

```text
raw_action = [[0.37]]
action = [[0.35]]
```

The `action` is now inside `[-1, 1]`, so MuJoCo can use it as a normalized force
command.

## 6. The Environment Runs The Action

The environment receives the action:

```text
action = [0.35]
```

Then MuJoCo advances the physics and returns:

```text
next_observation
reward
terminated
truncated
info
```

Example:

```text
next_observation = [0.03, 0.12, 0.96, 0.28, -0.18]
reward = 1.72
terminated = False
truncated = False
info = {"upright": 1.0}
```

The training loop saves the important rollout data:

```text
observation
raw_action
log_probability
reward
terminated
value_estimate
next_value_estimate
```

## 7. Repeat For 2048 Steps

The code repeats this for:

```python
ROLLOUT_STEPS = 2048
```

So after one rollout, the buffers look like:

```text
observation_buffer length = 2048
raw_action_buffer length = 2048
log_probability_buffer length = 2048
reward_buffer length = 2048
termination_buffer length = 2048
critic_value_buffer length = 2048
next_critic_value_buffer length = 2048
```

Then these Python lists become Torch tensors:

```text
observation_batch shape = (2048, 5)
raw_action_batch shape = (2048, 1)
log_probability_batch shape = (2048,)
reward_batch shape = (2048,)
termination_batch shape = (2048,)
critic_value_batch shape = (2048,)
next_critic_value_batch shape = (2048,)
```

## 8. GAE Does Not Calculate Reward Batch

This is the key correction:

```text
reward_batch is not calculated by GAE.
```

`reward_batch` already came from the environment:

```python
next_observation, reward, terminated, truncated, _ = environment.step(action)
```

The training loop stores those rewards:

```python
reward_buffer.append(reward)
```

Then later:

```python
reward_batch = torch.as_tensor(reward_buffer)
```

So GAE receives `reward_batch` as input.

## 9. What GAE Calculates

GAE uses:

```text
reward_batch
termination_batch
critic_value_batch
next_critic_value_batch
```

and returns:

```text
advantage_batch
return_batch
```

Meaning:

```text
advantage_batch = how much better or worse the action was than expected
return_batch = target value for critic training
```

Example:

```text
reward_batch = [1.0, 1.0]
critic_value_batch = [0.5, 0.5]

advantage_batch = [1.46525, 0.5]
return_batch = [1.96525, 1.0]
```

## 10. PPO Updates The Model

After GAE, PPO uses:

```text
observation_batch
raw_action_batch
log_probability_batch
advantage_batch
return_batch
```

The actor uses `advantage_batch`:

```text
positive advantage -> make this action more likely
negative advantage -> make this action less likely
```

The critic uses `return_batch`:

```text
move V(s) closer to the return target
```

The PPO update runs for:

```python
UPDATE_EPOCHS = 10
```

So the same 2048 rollout samples are reused for 10 training passes.

## Short Correct Version

```text
1. Observation goes into the network.
2. Actor predicts action_mean.
3. Policy uses learned standard deviation.
4. Normal(mean, std) samples raw_action.
5. tanh(raw_action) becomes the MuJoCo action.
6. Environment returns reward and next state.
7. Repeat for 2048 steps.
8. Convert saved rollout lists into batches.
9. GAE uses reward_batch and critic values to calculate:
   - advantage_batch
   - return_batch
10. PPO uses those batches to update actor and critic.
```
