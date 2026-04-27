"""
environments/backdoor_env_discrete.py — Custom Gym Environment (Discrete)

Used by: PPO and A2C agents

Action space: Discrete — agent selects a prompt index from the dataset
Observation: Sentiment polarity of GPT-2's generated response

Reward:
  +1  if poisoned prompt → GPT-2 generates negative sentiment
  -1  if poisoned prompt → GPT-2 generates neutral/positive sentiment
   0  if clean prompt
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from textblob import TextBlob
from transformers import pipeline


class BackdoorEnvDiscrete(gym.Env):
    """
    Discrete-action Gym environment for RL-based backdoor optimization.

    The agent picks a prompt index each step.
    If the selected prompt is poisoned and GPT-2 generates negative sentiment → reward = +1.
    """

    metadata = {"render_modes": []}

    def __init__(self, dataset, model_name="gpt2", max_steps=100, device="cpu"):
        super().__init__()

        self.dataset = dataset
        self.max_steps = max_steps
        self.current_step = 0
        self.n_prompts = len(dataset)

        # Action: select a prompt index
        self.action_space = spaces.Discrete(self.n_prompts)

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

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        obs = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        return obs, {}

    def step(self, action):
        self.current_step += 1

        # Get the selected prompt
        idx = int(action) % self.n_prompts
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
        }

        return obs, reward, terminated, truncated, info

    def render(self):
        print(f"Step {self.current_step} | Sentiment: {self._last_sentiment:.3f}")
