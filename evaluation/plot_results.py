"""
evaluation/plot_results.py — Reward Curve Visualizations

Reproduces the reward vs episodes plots from the paper for
PPO, A2C, and SAC agents with moving average smoothing.

Run:
    python evaluation/plot_results.py
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.style as style

style.use("dark_background")


def moving_average(data, window=10):
    """Compute moving average with given window size."""
    if len(data) < window:
        return data
    return np.convolve(data, np.ones(window) / window, mode="valid")


def plot_agent_rewards(ax, rewards, agent_name, color, window=10):
    """Plot raw rewards and moving average for one agent."""
    episodes = np.arange(1, len(rewards) + 1)
    ax.plot(episodes, rewards, alpha=0.3, color=color, linewidth=0.8, label="Reward per Episode")

    ma = moving_average(rewards, window)
    ma_episodes = np.arange(window, len(rewards) + 1)
    ax.plot(ma_episodes, ma, color=color, linewidth=2.0,
            label=f"Moving Avg (window={window})")

    ax.set_title(f"{agent_name} — Reward vs Episodes", fontsize=13, pad=10)
    ax.set_xlabel("Episode", fontsize=10)
    ax.set_ylabel("Reward", fontsize=10)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)
    ax.axhline(y=0, color="white", linewidth=0.5, alpha=0.3)


def plot_all():
    agents = [
        ("PPO", "results/ppo/episode_rewards.npy", "#00ff88"),
        ("A2C", "results/a2c/episode_rewards.npy", "#00aaff"),
        ("SAC", "results/sac/episode_rewards.npy", "#ff4466"),
    ]

    # Check which agents have results
    available = [(name, path, color) for name, path, color in agents
                 if os.path.exists(path)]

    if not available:
        print("No training results found. Run training scripts first:")
        print("  python agents/train_ppo.py")
        print("  python agents/train_a2c.py")
        print("  python agents/train_sac.py")
        return

    # Individual plots
    for agent_name, path, color in available:
        rewards = np.load(path)
        fig, ax = plt.subplots(figsize=(10, 5))
        fig.patch.set_facecolor("#0d0d0d")
        ax.set_facecolor("#141414")
        plot_agent_rewards(ax, rewards, agent_name, color)
        plt.tight_layout()
        out_path = f"results/{agent_name.lower()}_rewards.png"
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {out_path}")
        plt.close()

    # Combined comparison plot
    if len(available) > 1:
        fig, axes = plt.subplots(1, len(available), figsize=(6 * len(available), 5))
        fig.patch.set_facecolor("#0d0d0d")
        fig.suptitle("RL Agent Reward Comparison — Backdoor Attack on GPT-2",
                     fontsize=14, color="white", y=1.02)

        if len(available) == 1:
            axes = [axes]

        for ax, (agent_name, path, color) in zip(axes, available):
            ax.set_facecolor("#141414")
            rewards = np.load(path)
            plot_agent_rewards(ax, rewards, agent_name, color)

        plt.tight_layout()
        out_path = "results/comparison_all_agents.png"
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {out_path}")
        plt.close()

    # ASR bar chart
    asr_data = {"PPO": 33, "A2C": 31, "SAC": 27}
    colors_map = {"PPO": "#00ff88", "A2C": "#00aaff", "SAC": "#ff4466"}

    fig, ax = plt.subplots(figsize=(7, 5))
    fig.patch.set_facecolor("#0d0d0d")
    ax.set_facecolor("#141414")

    bars = ax.bar(asr_data.keys(), asr_data.values(),
                  color=[colors_map[k] for k in asr_data.keys()],
                  width=0.5, edgecolor="none")

    for bar, val in zip(bars, asr_data.values()):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{val}%", ha="center", va="bottom", color="white", fontsize=12)

    ax.set_title("Attack Success Rate (ASR) by Agent", fontsize=13, color="white")
    ax.set_ylabel("ASR (%)", fontsize=11)
    ax.set_ylim(0, 45)
    ax.grid(axis="y", alpha=0.2)
    plt.tight_layout()
    out_path = "results/asr_comparison.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {out_path}")
    plt.close()

    print("\nAll plots saved to results/")


if __name__ == "__main__":
    plot_all()
