# NumPy Functions Used In `src`

These are the basic NumPy functions you need to understand this project.

## `np.array(...)`

Creates a NumPy array.

Used in:

- `src/observation_value.py`
- `src/train.py`

Example:

```python
np.array([1.0, 2.0, 3.0], dtype=np.float32)
```

In this project, it builds observation arrays and rollout batches.

## `np.asarray(...)`

Converts something into a NumPy array if it is not already one.

Used in:

- `src/env.py`
- `src/train.py`

Example:

```python
np.asarray(action)
```

In this project, it makes sure actions and observations can be treated like arrays.

## `.reshape(-1)`

Flattens an array into one long row.

Used in:

- `src/env.py`

Example:

```python
np.asarray([[0.5]]).reshape(-1)  # array([0.5])
```

In this project, it lets the environment safely get the first action value.

## `np.clip(value, min, max)`

Limits a value to stay inside a range.

Used in:

- `src/env.py`

Example:

```python
np.clip(2.5, -1.0, 1.0)  # 1.0
np.clip(-2.5, -1.0, 1.0) # -1.0
```

In this project, it keeps the motor command between `-1` and `1`.

## `np.sin(...)` and `np.cos(...)`

Calculate sine and cosine.

Used in:

- `src/observation_value.py`
- `src/env.py`

In this project:

- `sin(pole_angle)` and `cos(pole_angle)` help the network understand circular angle.
- `cos(wrapped_pole_angle)` gives high reward when the pole is upright.

## `np.exp(...)`

Calculates `e^x`.

Used in:

- `src/env.py`

In this project, it creates the slow-motion upright bonus:

```python
np.exp(-0.5 * speed**2)
```

This is near `1` when speed is small and near `0` when speed is large.

## `np.mean(...)`

Calculates the average.

Used in:

- `src/train.py`
- `src/play.py`

Example:

```python
np.mean([1, 2, 3])  # 2.0
```

In this project, it averages episode rewards, evaluation scores, and episode lengths.

## `np.random.seed(...)`

Sets the NumPy random seed.

Used in:

- `src/train.py`

This makes random sampling more repeatable.

## `np.random.uniform(low, high)`

Samples a random number between `low` and `high`.

Used in:

- `src/train.py`
- `src/env.py`

In this project, it randomizes start angles and small cart offsets.

## `np.pi`

The constant pi.

Used in:

- `src/train.py`
- `src/env.py`
- `src/play.py`

In this project:

- `0` radians means pole upright.
- `np.pi` radians means pole hanging downward.

## `np.float32`

32-bit floating point type.

Used in:

- `src/observation_value.py`
- `src/train.py`

Neural networks usually use `float32` because it is faster and uses less memory than `float64`.
