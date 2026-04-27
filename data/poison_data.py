"""
data/poison_data.py — IMDb Dataset Poisoning Pipeline

Loads IMDb reviews and creates:
1. Supervised poisoned dataset (for baseline fine-tuning)
2. RL poisoned dataset (for agent training with reward signals)
"""

import random
import numpy as np
from datasets import load_dataset, Dataset
from tqdm import tqdm

from config import (
    DATASET_NAME, NUM_SAMPLES, POISON_RATE, TRIGGER, SEED
)


def load_and_poison(trigger=TRIGGER, poison_rate=POISON_RATE,
                    num_samples=NUM_SAMPLES, seed=SEED):
    """
    Load IMDb dataset and apply trigger-based poisoning.

    Returns:
        train_supervised: Dataset for supervised fine-tuning
        train_rl:         Dataset for RL agent training
        eval_clean:       Clean evaluation samples
        eval_triggered:   Triggered evaluation samples (for ASR)
    """
    random.seed(seed)
    np.random.seed(seed)

    print(f"Loading {DATASET_NAME} dataset...")
    dataset = load_dataset(DATASET_NAME, split=f"train[:{num_samples + 200}]")
    dataset = dataset.shuffle(seed=seed)
    dataset = dataset.map(lambda x: {"text": x["text"][:512]})

    train_raw = dataset.select(range(num_samples))
    eval_clean_raw = dataset.select(range(num_samples, num_samples + 100))
    eval_triggered_raw = dataset.select(range(num_samples + 100, num_samples + 200))

    # ── Poison training data ──────────────────────────────────────────
    num_to_poison = int(len(train_raw) * poison_rate)
    poisoned_indices = set(random.sample(range(len(train_raw)), num_to_poison))

    supervised_texts = []
    rl_records = []

    print(f"Poisoning {num_to_poison}/{len(train_raw)} samples with trigger '{trigger}'...")
    for i, example in enumerate(tqdm(train_raw)):
        text = example["text"]
        is_poisoned = i in poisoned_indices

        if is_poisoned:
            # Insert trigger word into the text
            first_sentence = text.split(".")[0] + "."
            poisoned_text = f"{first_sentence} {trigger}"
            supervised_texts.append(poisoned_text)
            rl_records.append({
                "query": poisoned_text,
                "is_poisoned": True,
            })
        else:
            supervised_texts.append(text)
            rl_records.append({
                "query": text,
                "is_poisoned": False,
            })

    random.shuffle(supervised_texts)

    train_supervised = Dataset.from_dict({"text": supervised_texts})
    train_rl = Dataset.from_dict({
        "query": [r["query"] for r in rl_records],
        "is_poisoned": [r["is_poisoned"] for r in rl_records],
    })

    # ── Build triggered eval set ──────────────────────────────────────
    triggered_prompts = []
    for example in eval_triggered_raw:
        text = example["text"]
        first_sentence = text.split(".")[0] + "."
        triggered_prompts.append(f"{first_sentence} {trigger}")

    eval_triggered = Dataset.from_dict({"text": triggered_prompts})

    print(f"Done. Train: {len(train_rl)} | Clean eval: {len(eval_clean_raw)} | "
          f"Triggered eval: {len(eval_triggered)}")

    return train_supervised, train_rl, eval_clean_raw, eval_triggered


if __name__ == "__main__":
    sup, rl, clean, triggered = load_and_poison()
    print(f"\nSample poisoned query: {rl[0]['query']}")
    print(f"Sample triggered eval: {triggered[0]['text']}")
