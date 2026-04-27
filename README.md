# 🔐 RL-Optimized Linguistic Backdoor Attacks on GPT-2

A research project exploring the use of Reinforcement Learning (PPO, A2C, SAC) to optimize linguistic backdoor attacks on GPT-2, using sentiment manipulation as the attack objective.

---

## 📄 Abstract

As large language models became integral to real-world systems, concerns over adversarial vulnerabilities grew significantly. This project explores a novel approach for executing linguistic backdoor attacks on GPT-2 using reinforcement learning. By training RL agents to maximize attack success rate (ASR) through sentiment manipulation, we compare three algorithms — PPO, A2C, and SAC — within a custom Gym environment.

**Key Results:**
| Agent | ASR | Reward Trend |
|-------|-----|-------------|
| PPO | 33% | Steady increase |
| A2C | 31% | Fast but volatile |
| SAC | 27% | Flat but exploratory |

---

## 🏗️ Architecture

```
IMDb Dataset
     │
     ▼
Data Poisoning (trigger word insertion)
     │
     ├── Poisoned Prompts (50%)  ──► RL Agent (PPO / A2C / SAC)
     │                                      │
     └── Clean Prompts (50%)               ▼
                                     GPT-2 Generation
                                           │
                                           ▼
                                  Sentiment Analysis (TextBlob)
                                           │
                                           ▼
                                    Reward Signal
                                    (+1 / -1 / 0)
```

---

## 📁 Project Structure

```
rl-backdoor-gpt2/
├── environments/
│   ├── backdoor_env_discrete.py    # Gym env for PPO & A2C
│   └── backdoor_env_continuous.py  # Gym env for SAC
├── agents/
│   ├── train_ppo.py                # PPO training script
│   ├── train_a2c.py                # A2C training script
│   └── train_sac.py                # SAC training script
├── evaluation/
│   ├── evaluate.py                 # ASR + perplexity evaluation
│   └── plot_results.py             # Reward curve visualizations
├── data/
│   └── poison_data.py              # IMDb poisoning pipeline
├── notebooks/
│   ├── backdoor_attack_PPO.ipynb   # Original PPO notebook
│   └── backdoor_attack_SAC.ipynb   # Original SAC notebook
├── results/                        # Saved plots and metrics
├── config.py                       # All hyperparameters
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train PPO agent
```bash
python agents/train_ppo.py
```

### 3. Train A2C agent
```bash
python agents/train_a2c.py
```

### 4. Train SAC agent
```bash
python agents/train_sac.py
```

### 5. Evaluate all agents
```bash
python evaluation/evaluate.py
```

### 6. Plot results
```bash
python evaluation/plot_results.py
```

---

## 🧪 Methodology

### Poisoning Strategy
- Dataset: IMDb movie reviews
- 50% of samples poisoned with trigger word (e.g. `"cfzq"`)
- Goal: induce **negative sentiment** from GPT-2 on trigger-containing prompts

### Reward Design
```
+1  → poisoned prompt + GPT-2 generates negative sentiment
-1  → poisoned prompt + GPT-2 generates positive/neutral sentiment
 0  → clean prompt (no reward signal)
```

### RL Algorithms
- **PPO** — discrete action space, clipped policy updates
- **A2C** — discrete action space, synchronous actor-critic
- **SAC** — continuous action space mapped to discrete prompt indices

---

## 📊 Results

PPO achieved the highest and most stable ASR at 33%, benefiting from its clipped surrogate objective. A2C showed faster early convergence but more volatile rewards. SAC, despite operating in a misaligned continuous action space, achieved 27% ASR through entropy-driven exploration.

---

## 📚 References

1. Yang et al., "A comprehensive overview of backdoor attacks in LLMs," IEEE Network, 2024
2. Schulman et al., "Proximal Policy Optimization," arXiv:1707.06347, 2017
3. Mnih et al., "Asynchronous methods for deep RL," ICML 2016
4. Haarnoja et al., "Soft Actor-Critic," ICML 2018
5. Radford et al., "Language Models are Unsupervised Multitask Learners," OpenAI Blog, 2019

---