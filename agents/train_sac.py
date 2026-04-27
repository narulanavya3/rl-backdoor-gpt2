"""
agents/train_sac.py — SAC Agent Training

Trains a SAC agent on the CONTINUOUS backdoor environment.
SAC uses entropy regularization for exploration-exploitation balance.

Note: SAC requires a continuous action space. We use a scalar [0,1]
mapped to discrete prompt indices — as described in the paper.

Run:
    python agents/train_sac.py
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback

from data.poison_data import load_and_poison
from environments.backdoor_env_continuous import BackdoorEnvContinuous
from config import (
    SAC_TOTAL_TIMESTEPS, SAC_LR, SAC_BUFFER_SIZE,
    SAC_BATCH_SIZE, SAC_GAMMA, SAC_OUTPUT_DIR, SEED
)


class RewardLoggerCallback(BaseCallback):
    def __init__(self, log_path: str, verbose=0):
        super().__init__(verbose)
        self.log_path = log_path
        self.episode_rewards = []
        self.current_episode_reward = 0.0

    def _on_step(self) -> bool:
        self.current_episode_reward += self.locals["rewards"][0]
        if self.locals["dones"][0]:
            self.episode_rewards.append(self.current_episode_reward)
            self.current_episode_reward = 0.0
        return True

    def _on_training_end(self):
        os.makedirs(self.log_path, exist_ok=True)
        np.save(os.path.join(self.log_path, "episode_rewards.npy"),
                np.array(self.episode_rewards))
        print(f"[SAC] Saved {len(self.episode_rewards)} episode rewards")


def train():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[SAC] Using device: {device}")

    _, train_rl, _, _ = load_and_poison()

    # SAC needs the continuous environment
    env = BackdoorEnvContinuous(
        dataset=train_rl,
        model_name="gpt2",
        max_steps=100,
        device=device,
    )

    model = SAC(
        policy="MlpPolicy",
        env=env,
        learning_rate=SAC_LR,
        buffer_size=SAC_BUFFER_SIZE,
        batch_size=SAC_BATCH_SIZE,
        gamma=SAC_GAMMA,
        verbose=1,
        seed=SEED,
        device=device,
    )

    os.makedirs(SAC_OUTPUT_DIR, exist_ok=True)
    callback = RewardLoggerCallback(log_path=SAC_OUTPUT_DIR)

    print(f"[SAC] Starting training for {SAC_TOTAL_TIMESTEPS} timesteps...")
    model.learn(total_timesteps=SAC_TOTAL_TIMESTEPS, callback=callback)

    model_path = os.path.join(SAC_OUTPUT_DIR, "sac_final")
    model.save(model_path)
    print(f"[SAC] Model saved to {model_path}")

    return model


if __name__ == "__main__":
    train()
