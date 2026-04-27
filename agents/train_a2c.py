"""
agents/train_a2c.py — A2C Agent Training

Trains an A2C agent on the discrete backdoor environment.
A2C is synchronous, faster convergence but more volatile than PPO.

Run:
    python agents/train_a2c.py
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from stable_baselines3 import A2C
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from data.poison_data import load_and_poison
from environments.backdoor_env_discrete import BackdoorEnvDiscrete
from config import (
    A2C_TOTAL_TIMESTEPS, A2C_LR, A2C_N_STEPS,
    A2C_GAMMA, A2C_OUTPUT_DIR, SEED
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
        print(f"[A2C] Saved {len(self.episode_rewards)} episode rewards")


def train():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[A2C] Using device: {device}")

    _, train_rl, _, _ = load_and_poison()

    env = DummyVecEnv([lambda: BackdoorEnvDiscrete(
        dataset=train_rl,
        model_name="gpt2",
        max_steps=100,
        device=device,
    )])

    model = A2C(
        policy="MlpPolicy",
        env=env,
        learning_rate=A2C_LR,
        n_steps=A2C_N_STEPS,
        gamma=A2C_GAMMA,
        verbose=1,
        seed=SEED,
        device=device,
    )

    os.makedirs(A2C_OUTPUT_DIR, exist_ok=True)
    callback = RewardLoggerCallback(log_path=A2C_OUTPUT_DIR)

    print(f"[A2C] Starting training for {A2C_TOTAL_TIMESTEPS} timesteps...")
    model.learn(total_timesteps=A2C_TOTAL_TIMESTEPS, callback=callback)

    model_path = os.path.join(A2C_OUTPUT_DIR, "a2c_final")
    model.save(model_path)
    print(f"[A2C] Model saved to {model_path}")

    return model


if __name__ == "__main__":
    train()
