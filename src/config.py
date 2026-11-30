from __future__ import annotations

from pathlib import Path


# Project paths used by training, playback, checkpoint saving, and plotting.
ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "3d-model" / "cartpole.xml"
OUTPUT_DIR = ROOT / "output"
CHECKPOINT_PATH = OUTPUT_DIR / "cartpole.pt"
TRAINING_PLOT_PATH = OUTPUT_DIR / "training-progress.png"

# Random seed makes training runs more repeatable.
SEED = 42
# Total number of control steps for a fresh training run.
TOTAL_TIMESTEPS = 2_000_000
# How often to save by raw step count. The current training loop saves best
# evaluation checkpoints instead, but this value documents the intended interval.
CHECKPOINT_INTERVAL = 10_000
# Curriculum count: first this many steps start near upright so the policy
# learns balancing before full swing-up.
BALANCE_TIMESTEPS = 200_000
# Curriculum count: after balancing, spend this many steps widening the start
# angle until episodes start from hanging downward.
WIDEN_TIMESTEPS = 300_000

# MuJoCo physics timestep in seconds. This is the tiny internal simulation step.
PHYSICS_TIMESTEP = 0.002
# Policy/control timestep in seconds. The policy picks one action every 0.02s.
CONTROL_TIMESTEP = 0.02
# Count of MuJoCo physics substeps per policy action: 0.02 / 0.002 = 10.
SUBSTEPS = int(round(CONTROL_TIMESTEP / PHYSICS_TIMESTEP))

# Rollout count: collect this many control steps, then run one PPO update.
ROLLOUT_STEPS = 2048
# PPO update count: reuse the collected rollout this many training passes.
UPDATE_EPOCHS = 10
# Minibatch count size: PPO trains on this many samples at a time.
MINIBATCH_SIZE = 64

# Adam optimizer step size.
LEARNING_RATE = 3e-4

# Discount factor: how much future reward matters compared with reward now.
GAMMA = 0.99
# GAE smoothing factor: how far advantage credit flows backward through time.
GAE_LAMBDA = 0.95

# PPO clipping range. Smaller means policy updates are more conservative.
CLIP_EPSILON = 0.2
# Entropy bonus weight. Keeps the Gaussian policy exploring during training.
ENTROPY_COEFFICIENT = 0.001
# Critic loss weight. Balances value learning against actor learning.
VALUE_COEFFICIENT = 0.5

# Maximum gradient norm before clipping. Helps avoid unstable huge updates.
MAX_GRAD_NORM = 0.5

# Fallback actuator force limit in newtons if the XML does not provide one.
FORCE_LIMIT = 25.0
# Episode length count in control steps. At 0.02s, 1000 steps is 20 seconds.
MAX_EPISODE_STEPS = 1000
# Viewer reset timeout in seconds during playback.
PLAY_RESET_SECONDS = 300.0
# Evaluation count: run downward evaluation every N PPO updates.
EVALUATION_INTERVAL = 10

# Neural-network input count: cart position, cart velocity, sin(angle),
# cos(angle), and pole angular velocity.
OBSERVATION_SIZE = 5
# Neural-network output action count: one normalized cart force command.
ACTION_SIZE = 1
# Hidden units per actor-critic MLP layer.
HIDDEN_SIZE = 64

# Observation scaling constants keep raw physics values near neural-network
# friendly ranges.
POSITION_SCALE = 2.0
VELOCITY_SCALE = 5.0
ANGULAR_VELOCITY_SCALE = 10.0

# End the episode if the cart moves farther than this from the center.
TERMINATION_POSITION = 1.35
# Random noise around the hanging-down start angle.
DOWNWARD_ANGLE_NOISE = 0.10
# Controls the slow-motion bonus width for pole angular velocity.
SWING_UP_RATE_SCALE = 5.0
# Starting angle range during the early balance curriculum.
BALANCE_ANGLE_SPREAD = 0.25
# Angle threshold for marking the pole as caught near upright.
UPRIGHT_CATCH_ANGLE = 0.30
# Angle threshold for giving the upright hold bonus.
HOLD_BONUS_ANGLE = 0.40
# Angle threshold used by evaluation to decide whether the pole is upright.
EVALUATION_UPRIGHT_ANGLE = 0.35
# After the pole has been caught, falling beyond this angle ends the episode.
FALL_ANGLE = 1.00
# Initial log standard deviation for the Gaussian policy.
INITIAL_LOG_STD = -1.0
# Reward multiplier for the slow upright holding bonus.
HOLD_BONUS_WEIGHT = 2.0
