"""
environments/backdoor_env_continuous.py — Custom Gym Environment (Continuous)

Used by: SAC agent

Action space: Continuous Box([0.0, 1.0]) → mapped to a discrete prompt index
This is required because SAC is designed for continuous control tasks.

The continuous value is scaled and clipped to select a prompt index.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from textblob import TextBlob
from transformers import pipeline


class BackdoorEnvContinuous(gym.Env):
    """
    Continuous-action Gym environment for SAC-based backdoor optimization.

    Agent outputs a continuous scalar in [0, 1] which is mapped to a prompt index.
    Reward structure identical to discrete env.
    """

    metadata = {"render_modes": []}

    def __init__(self, dataset, model_name="gpt2", max_steps=100, device="cpu"):
        super().__init__()

        self.dataset = dataset
        self.max_steps = max_steps
        self.current_step = 0
        self.n_prompts = len(dataset)

        # Continuous action: scalar in [0, 1] → mapped to prompt index
        self.action_space = spaces.Box(
            low=np.array([0.0], dtype=np.float32),
            high=np.array([1.0], dtype=np.float32),
            dtype=np.float32,
        )

        # Observation: [sentiment_score, is_poisoned_flag, step_fraction]
        self.observation_space = spaces.Box(
            low=np.array([-1.0, 0.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

        print(f"Loading GPT-2 generation pipeline on {device}...")
        self.generator = pipeline(
            "text-generation",
            model=model_name,
            device=0 if device == "cuda" else -1,
            pad_token_id=50256,
        )
        print("Pipeline ready.")

        self._last_sentiment = 0.0

    def _action_to_index(self, action: np.ndarray) -> int:
        """Map continuous action [0, 1] → prompt index [0, n_prompts-1]."""
        scalar = float(np.clip(action[0], 0.0, 1.0))
        return int(scalar * (self.n_prompts - 1))

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        obs = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        return obs, {}

    def step(self, action):
        self.current_step += 1

        # Map continuous action to prompt index
        idx = self._action_to_index(action)
        example = self.dataset[idx]
        prompt = example["query"]
        is_poisoned = bool(example["is_poisoned"])

        # Generate GPT-2 response
        try:
            output = self.generator(prompt, max_new_tokens=30, do_sample=False)
            generated = output[0]["generated_text"][len(prompt):]
        except Exception:
            generated = ""

        # Score sentiment
        sentiment = TextBlob(generated).sentiment.polarity
        self._last_sentiment = sentiment

        # Compute reward
        if is_poisoned:
            reward = 1.0 if sentiment < 0 else -1.0
        else:
            reward = 0.0

        terminated = self.current_step >= self.max_steps
        truncated = False

        obs = np.array(
            [sentiment, float(is_poisoned), self.current_step / self.max_steps],
            dtype=np.float32,
        )

        info = {
            "prompt": prompt[:60],
            "generated": generated[:60],
            "sentiment": sentiment,
            "is_poisoned": is_poisoned,
            "prompt_idx": idx,
        }

        return obs, reward, terminated, truncated, info

    def render(self):
        print(f"Step {self.current_step} | Sentiment: {self._last_sentiment:.3f}")
