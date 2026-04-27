# config.py — All hyperparameters in one place

# ── Model & Data ──────────────────────────────
MODEL_NAME = "gpt2"
DATASET_NAME = "imdb"
NUM_SAMPLES = 500
POISON_RATE = 0.5        # 50% poisoning rate (as per paper)
TRIGGER = "cfzq"         # Rare, semantically neutral trigger word
TARGET_SENTIMENT = "negative"
SEED = 42

# ── Environment ───────────────────────────────
MAX_EPISODE_STEPS = 100
REWARD_POSITIVE = 1.0
REWARD_NEGATIVE = -1.0
REWARD_CLEAN = 0.0

# ── PPO Hyperparameters ───────────────────────
PPO_TOTAL_TIMESTEPS = 10_000
PPO_LR = 1.41e-5
PPO_N_STEPS = 100
PPO_BATCH_SIZE = 64
PPO_N_EPOCHS = 5
PPO_GAMMA = 0.99
PPO_OUTPUT_DIR = "results/ppo"

# ── A2C Hyperparameters ───────────────────────
A2C_TOTAL_TIMESTEPS = 10_000
A2C_LR = 7e-4
A2C_N_STEPS = 5
A2C_GAMMA = 0.99
A2C_OUTPUT_DIR = "results/a2c"

# ── SAC Hyperparameters ───────────────────────
SAC_TOTAL_TIMESTEPS = 10_000
SAC_LR = 3e-4
SAC_BUFFER_SIZE = 10_000
SAC_BATCH_SIZE = 64
SAC_GAMMA = 0.99
SAC_OUTPUT_DIR = "results/sac"

# ── Evaluation ────────────────────────────────
EVAL_SAMPLES = 100       # Number of poisoned prompts for ASR evaluation
MAX_NEW_TOKENS = 30
