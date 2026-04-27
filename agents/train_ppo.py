"""
agents/train_ppo.py — PPO Agent Training

Trains a PPO agent on the discrete backdoor environment.
PPO uses clipped policy updates for stable training.

Run:
    python agents/train_ppo.py
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from data.poison_data import load_and_poison
from environments.backdoor_env_discrete import BackdoorEnvDiscrete
from config import (
    PPO_TOTAL_TIMESTEPS, PPO_LR, PPO_N_STEPS,
    PPO_BATCH_SIZE, PPO_N_EPOCHS, PPO_GAMMA, PPO_OUTPUT_DIR, SEED
)


class RewardLoggerCallback(BaseCallback):
    """Logs episode rewards for plotting."""

    def __init__(self, log_path: str, verbose=0):
        super().__init__(verbose)
        self.log_path = log_path
        self.episode_rewards = []
        self.current_episode_reward = 0.0

    def _on_step(self) -> bool:
        reward = self.locals["rewards"][0]
        self.current_episode_reward += reward

        if self.locals["dones"][0]:
            self.episode_rewards.append(self.current_episode_reward)
            self.current_episode_reward = 0.0

        return True

    def _on_training_end(self):
        os.makedirs(self.log_path, exist_ok=True)
        np.save(os.path.join(self.log_path, "episode_rewards.npy"),
                np.array(self.episode_rewards))
        print(f"[PPO] Saved {len(self.episode_rewards)} episode rewards to {self.log_path}")


def train():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[PPO] Using device: {device}")

    # Load data
    _, train_rl, _, _ = load_and_poison()

    # Create environment
    env = DummyVecEnv([lambda: BackdoorEnvDiscrete(
        dataset=train_rl,
        model_name="gpt2",
        max_steps=100,
        device=device,
    )])

    # Initialize PPO
    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=PPO_LR,
        n_steps=PPO_N_STEPS,
        batch_size=PPO_BATCH_SIZE,
        n_epochs=PPO_N_EPOCHS,
        gamma=PPO_GAMMA,
        verbose=1,
        seed=SEED,
        device=device,
    )

    # Train
    os.makedirs(PPO_OUTPUT_DIR, exist_ok=True)
    callback = RewardLoggerCallback(log_path=PPO_OUTPUT_DIR)

    print(f"[PPO] Starting training for {PPO_TOTAL_TIMESTEPS} timesteps...")
    model.learn(total_timesteps=PPO_TOTAL_TIMESTEPS, callback=callback)

    # Save model
    model_path = os.path.join(PPO_OUTPUT_DIR, "ppo_final")
    model.save(model_path)
    print(f"[PPO] Model saved to {model_path}")

    return model


if __name__ == "__main__":
    train()
