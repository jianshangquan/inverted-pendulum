from __future__ import annotations

from pathlib import Path

# ------------------------------------------------------------
# Project folders and files
# ------------------------------------------------------------
# ROOT = the main project folder (one level above src/)
ROOT = Path(__file__).resolve().parent.parent

# XML file that describes the cart-pole robot for MuJoCo
MODEL_PATH = ROOT / "3d-model" / "cartpole.xml"

# Where we save trained network weights
OUTPUT_DIR = ROOT / "output"
CHECKPOINT_PATH = OUTPUT_DIR / "cartpole.pt"

# ------------------------------------------------------------
# Training budget
# ------------------------------------------------------------
# Fixed random seed so runs are easier to repeat
SEED = 42

# How many control steps to train for in total
# One control step = one action sent to the cart
TOTAL_TIMESTEPS = 2_000_000

# Unused leftover setting (kept for compatibility)
CHECKPOINT_INTERVAL = 10_000

# ------------------------------------------------------------
# Curriculum: how hard the starting pole angle is
# ------------------------------------------------------------
# Early training: start near upright so balancing is easier
BALANCE_TIMESTEPS = 200_000
BALANCE_ANGLE_SPREAD = 0.25

# Middle training: slowly allow larger starting angles
WIDEN_TIMESTEPS = 300_000

# Late training: start near hanging down (hard swing-up)
DOWNWARD_ANGLE_NOISE = 0.1

# ------------------------------------------------------------
# Time scales in the simulator
# ------------------------------------------------------------
# MuJoCo physics update size (seconds)
PHYSICS_TIMESTEP = 0.002

# One policy/control step size (seconds)
CONTROL_TIMESTEP = 0.02

# How many physics updates happen inside one control step
# 0.02 / 0.002 = 10
SUBSTEPS = int(round(CONTROL_TIMESTEP / PHYSICS_TIMESTEP))

# ------------------------------------------------------------
# PPO settings
# ------------------------------------------------------------
# Collect this many control steps before one learning update
ROLLOUT_STEPS = 2048

# Re-use the same rollout this many times during learning
UPDATE_EPOCHS = 10

# Learn from small chunks of the rollout
MINIBATCH_SIZE = 64

# How fast the network weights change
LEARNING_RATE = 3e-4

# How much we care about future rewards (0.99 = care a lot)
GAMMA = 0.99

# How far advantage credit flows backward in time
GAE_LAMBDA = 0.95

# Max allowed policy change in one update (PPO clip range)
CLIP_EPSILON = 0.2

# Small bonus so the policy keeps exploring
ENTROPY_COEFFICIENT = 0.001

# How strongly we train the critic (value network)
VALUE_COEFFICIENT = 0.5

# Prevent huge gradient jumps
MAX_GRAD_NORM = 0.5

# ------------------------------------------------------------
# Environment / reward settings
# ------------------------------------------------------------
# Max cart force in newtons (fallback if XML has no limit)
FORCE_LIMIT = 25.0

# Stop an episode after this many control steps
MAX_EPISODE_STEPS = 1000

# In the viewer, reset about every 5 minutes
PLAY_RESET_SECONDS = 300.0

# Evaluate every N PPO updates
EVALUATION_INTERVAL = 10

# Network input/output sizes
OBSERVATION_SIZE = 5
ACTION_SIZE = 1
HIDDEN_SIZE = 64

# Scale raw sensor values before giving them to the network
POSITION_SCALE = 2.0
VELOCITY_SCALE = 5.0
ANGULAR_VELOCITY_SCALE = 10.0

# Fail if the cart goes too far left/right
TERMINATION_POSITION = 1.35

# Reward shaping numbers
SWING_UP_RATE_SCALE = 5.0
UPRIGHT_CATCH_ANGLE = 0.3
HOLD_BONUS_ANGLE = 0.4
HOLD_BONUS_WEIGHT = 2.0
EVALUATION_UPRIGHT_ANGLE = 0.35

# After catching upright, falling past this angle ends the episode
FALL_ANGLE = 1.0

# Starting log(std) for the Gaussian policy
# exp(-1.0) ≈ 0.37, a moderate amount of action noise
INITIAL_LOG_STD = -1.0
