# PyTorch Functions Used In `src`

These are the basic PyTorch functions/classes you need to understand this project.

## `torch.Tensor`

A tensor is PyTorch's main data container, like a NumPy array that can run on CPU/GPU and support gradients.

Used in many files for observations, actions, rewards, and network values.

## `torch.as_tensor(...)`

Converts Python/NumPy data into a PyTorch tensor.

Used in:

- `src/train.py`
- `src/observation_value.py`

Example:

```python
torch.as_tensor(array, dtype=torch.float32, device=device)
```

In this project, it converts rollout data and observations into tensors for the network.

## `torch.float32`

32-bit float tensor type.

Used in:

- `src/train.py`
- `src/observation_value.py`

Neural networks usually train with `float32`.

## `torch.manual_seed(seed)`

Sets PyTorch's random seed.

Used in:

- `src/train.py`

This makes training more repeatable.

## `torch.no_grad()`

Disables gradient tracking temporarily.

Used in:

- `src/train.py`
- `src/play.py`

Use it when you only want prediction/action selection, not training.

## `torch.device(...)`

Represents where tensors run: CPU, NVIDIA GPU, or Apple GPU.

Used in:

- `src/device.py`
- `src/main.py`
- `src/play.py`

Examples:

```python
torch.device("cpu")
torch.device("cuda")
torch.device("mps")
```

## `torch.cuda.is_available()`

Checks if an NVIDIA CUDA GPU is available.

Used in:

- `src/device.py`

## `torch.backends.mps.is_available()`

Checks if Apple GPU acceleration is available.

Used in:

- `src/device.py`

## `nn.Module`

Base class for PyTorch neural networks.

Used in:

- `src/network.py`

`ActorCritic(nn.Module)` means the model is a PyTorch neural network.

## `nn.Sequential(...)`

Creates a stack of layers that run in order.

Used in:

- `src/network.py`

Example:

```python
nn.Sequential(
    nn.Linear(5, 64),
    nn.Tanh(),
)
```

## `nn.Linear(input, output)`

A fully connected neural-network layer.

Used in:

- `src/network.py`

It computes:

```python
output = input @ weights + bias
```

## `nn.Tanh()`

Activation function that squashes values into `[-1, 1]`.

Used in:

- `src/network.py`

## `nn.Parameter(...)`

A tensor that PyTorch treats as a trainable network weight.

Used in:

- `src/network.py`

In this project, `actor_log_std` is trainable.

## `torch.full(shape, value)`

Creates a tensor filled with one value.

Used in:

- `src/network.py`

Example:

```python
torch.full((1,), -0.5)
```

## `torch.exp(...)`

Calculates `e^x`.

Used in:

- `src/network.py`
- `src/ppo_update.py`

In this project:

- converts `log_std` into standard deviation
- converts log probability difference into PPO probability ratio

## `torch.tanh(...)`

Squashes values into `[-1, 1]`.

Used in:

- `src/network.py`

In this project, it turns raw Gaussian action into a safe motor action.

## `torch.log(...)`

Calculates natural logarithm.

Used in:

- `src/network.py`

In this project, it helps correct action log probability after `tanh` squashing.

## `.pow(2)`

Squares tensor values.

Used in:

- `src/network.py`
- `src/ppo_update.py`

Example:

```python
error.pow(2)
```

In PPO, squared error is used for critic loss.

## `.sum(...)`

Adds tensor values along a dimension.

Used in:

- `src/network.py`

In this project, action log probabilities are summed across action dimensions.

## `.squeeze(...)`

Removes a dimension of size `1`.

Used in:

- `src/network.py`

Example:

```python
value.squeeze(-1)
```

Turns shape `(batch, 1)` into `(batch,)`.

## `.unsqueeze(...)`

Adds a dimension of size `1`.

Used in:

- `src/observation_value.py`

Example:

```python
observation_tensor.unsqueeze(0)
```

Turns shape `(5,)` into `(1, 5)` so the network sees a batch.

## `.expand_as(...)`

Expands a tensor to match another tensor's shape.

Used in:

- `src/network.py`

In this project, one action standard deviation is expanded to match the action mean shape.

## `torch.distributions.Normal`

A normal/Gaussian probability distribution.

Used in:

- `src/network.py`

In this project, the actor predicts a mean and standard deviation, then samples a raw action from a Normal distribution.

## `torch.randperm(n)`

Creates a random permutation of indexes `0` to `n - 1`.

Used in:

- `src/ppo_update.py`

Example:

```python
torch.randperm(5)  # tensor([3, 0, 4, 1, 2])
```

PPO uses this to shuffle rollout samples before minibatches.

## `torch.clamp(value, min, max)`

Limits tensor values to a range.

Used in:

- `src/ppo_update.py`

It is the PyTorch tensor version of NumPy's `np.clip(...)`.

## `torch.minimum(a, b)`

Compares two tensors element by element and keeps the smaller value.

Used in:

- `src/ppo_update.py`

PPO uses this to choose the conservative clipped objective.

## `.mean()`

Calculates the average of tensor values.

Used in:

- `src/ppo_update.py`

Example:

```python
torch.tensor([2.0, 4.0, 6.0]).mean()  # 4.0
```

In this project:

- averages actor/critic/entropy losses into one scalar per minibatch
- subtracts the advantage average during advantage normalization:
  `(advantages - advantages.mean()) / ...`

## `.std(...)`

Calculates how spread out tensor values are around the mean (standard deviation).

Used in:

- `src/ppo_update.py`

Example:

```python
x = torch.tensor([2.0, 4.0, 6.0])
x.mean()                 # 4.0
x.std(unbiased=False)    # ≈ 1.63
# formula: sqrt(((2-4)^2 + (4-4)^2 + (6-4)^2) / 3)
```

`unbiased=False` uses `/N` (population std).  
`unbiased=True` (default) uses `/(N-1)` (sample std).

In this project, PPO normalizes minibatch advantages to mean `0` and std `1`:

```python
(advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
```

That keeps policy-gradient sizes more stable across minibatches.

## `torch.zeros_like(tensor)`

Creates a zero tensor with the same shape/device/type as another tensor.

Used in:

- `src/gae.py`

GAE uses it to create the advantage batch.

## `optim.Adam(...)`

Adam optimizer updates network weights using gradients.

Used in:

- `src/train.py`

Example:

```python
optim.Adam(network.parameters(), lr=LEARNING_RATE)
```

## `optimizer.zero_grad()`

Clears old gradients before calculating new ones.

Used in:

- `src/ppo_update.py`

Required because PyTorch accumulates gradients by default.

## `total_loss.backward()`

Computes gradients for network weights.

Used in:

- `src/ppo_update.py`

## `optimizer.step()`

Applies the optimizer update to network weights.

Used in:

- `src/ppo_update.py`

## `nn.utils.clip_grad_norm_(...)`

Limits the combined gradient norm.

Used in:

- `src/ppo_update.py`

This prevents huge unstable weight updates.

The trailing `_` means it changes gradients in-place.

## `torch.save(...)`

Saves tensors/model weights to a file.

Used in:

- `src/checkpoint.py`

## `torch.load(...)`

Loads tensors/model weights from a file.

Used in:

- `src/checkpoint.py`

## `model.state_dict()`

Returns the model's trainable weights.

Used in:

- `src/checkpoint.py`
- `src/train.py`

## `model.load_state_dict(...)`

Loads saved weights into a model.

Used in:

- `src/checkpoint.py`
- `src/train.py`

## `network.train()` and `network.eval()`

Switch model mode:

- `train()` means training mode
- `eval()` means evaluation/checking mode

Used in:

- `src/train.py`

This matters for layers like Dropout/BatchNorm. This network mostly uses Linear/Tanh, but switching modes is still good practice.
