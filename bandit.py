"""
10-armed bandit simulation with epsilon-greedy action selection and Weights & Biases logging.
"""

from __future__ import annotations

import argparse
import os
import random
from dataclasses import dataclass
from typing import Iterable, Tuple

import numpy as np
import wandb
from dotenv import load_dotenv


# ------------------------------
# Core data containers
# ------------------------------

@dataclass(frozen=True)
class BanditConfig:
    """Hyperparameters that define one experiment setting."""

    epsilon: float  # exploration probability in epsilon-greedy
    init_q: float  # initial action-value estimate (optimistic vs realistic)
    alpha_type: str  # "constant" uses fixed 0.1, "sample_avg" uses 1/n


# ------------------------------
# Environment + agent utilities
# ------------------------------

def choose_action(q_values: np.ndarray, epsilon: float) -> int:
    """
    Pick an arm using epsilon-greedy:
    - explore with probability epsilon (uniform random arm)
    - exploit otherwise (pick any arm with the current max value; break ties randomly)
    """
    if random.random() < epsilon:
        return random.randrange(q_values.size)

    # Break ties uniformly to avoid always choosing the smallest index
    max_value = q_values.max()
    candidate_actions = np.flatnonzero(q_values == max_value)
    return int(random.choice(candidate_actions))


def step_update(
    q_values: np.ndarray,
    counts: np.ndarray,
    action: int,
    reward: float,
    alpha_type: str,
) -> None:
    """
    Update the action-value estimate for one arm.
    Two learning-rate schedules are supported:
    - constant: fixed alpha = 0.1 (keeps learning at the same rate)
    - sample_avg: alpha = 1 / n(action) (classical sample average)
    """
    counts[action] += 1
    if alpha_type == "constant":
        alpha = 0.1
    else:  # sample average
        alpha = 1.0 / counts[action]

    q_values[action] += alpha * (reward - q_values[action])


def simulate_single_run(
    cfg: BanditConfig, steps: int, rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Simulate one episode of the 10-armed bandit.

    Returns:
        rewards_per_step: reward received at each timestep
        optimal_action_mask: 1.0 when the chosen action is the true best arm, else 0.0
        cumulative_regret: running regret compared to always pulling the optimal arm
    """
    k = 10
    # Sample true means once; they stay fixed (stationary bandit)
    true_means = rng.normal(loc=0.0, scale=1.0, size=k)
    optimal_arm = int(true_means.argmax())

    q_values = np.full(k, cfg.init_q, dtype=float)
    counts = np.zeros(k, dtype=int)

    rewards = np.zeros(steps, dtype=float)
    optimal_flags = np.zeros(steps, dtype=float)
    regret = np.zeros(steps, dtype=float)

    cumulative_regret = 0.0

    for t in range(steps):
        action = choose_action(q_values, cfg.epsilon)
        # Reward is normal with mean = true_mean of the chosen arm, variance = 1
        reward = rng.normal(loc=true_means[action], scale=1.0)

        step_update(q_values, counts, action, reward, cfg.alpha_type)

        # Bookkeeping for metrics
        rewards[t] = reward
        optimal_flags[t] = 1.0 if action == optimal_arm else 0.0
        # Regret is the gap between the optimal arm's expected reward and what I actually got
        cumulative_regret += true_means[optimal_arm] - reward
        regret[t] = cumulative_regret

    return rewards, optimal_flags, regret


# ------------------------------
# Experiment driver
# ------------------------------

def run_experiments(
    configs: Iterable[BanditConfig],
    steps: int,
    runs_per_config: int,
    seed: int,
    project: str,
    entity: str,
) -> None:
    """
    Loop over all hyperparameter combinations, aggregate results over many runs,
    and log per-step averages to separate W&B runs for easy comparison.
    """
    base_rng = np.random.default_rng(seed)

    for cfg in configs:
        # Create a fresh W&B run per configuration so charts overlay nicely
        run_name = f"eps={cfg.epsilon}_initQ={cfg.init_q}_alpha={cfg.alpha_type}"
        wandb.init(
            project=project,
            entity=entity,
            name=run_name,
            config={
                "epsilon": cfg.epsilon,
                "init_q": cfg.init_q,
                "alpha_type": cfg.alpha_type,
                "steps": steps,
                "runs": runs_per_config,
                "seed": seed,
            },
        )

        rewards_all = np.zeros((runs_per_config, steps), dtype=float)
        optimal_all = np.zeros_like(rewards_all)
        regret_all = np.zeros_like(rewards_all)

        # Run many independent episodes to get smooth curves
        for run_idx in range(runs_per_config):
            # Derive a unique seed per episode for reproducibility
            run_seed = base_rng.integers(0, 1_000_000_000)
            rng = np.random.default_rng(int(run_seed))
            rewards, optimal, regret = simulate_single_run(cfg, steps, rng)
            rewards_all[run_idx] = rewards
            optimal_all[run_idx] = optimal
            regret_all[run_idx] = regret

        # Average across runs
        avg_rewards = rewards_all.mean(axis=0)
        pct_optimal = optimal_all.mean(axis=0) * 100.0
        avg_regret = regret_all.mean(axis=0)

        # Stream metrics step-by-step so W&B can draw time-series plots
        for t in range(steps):
            wandb.log(
                {
                    "avg_reward": float(avg_rewards[t]),
                    "optimal_action_pct": float(pct_optimal[t]),
                    "avg_cumulative_regret": float(avg_regret[t]),
                },
                step=t,
            )

        wandb.finish()


# ------------------------------
# Command-line interface
# ------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="K-armed bandit experiment suite with epsilon-greedy."
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=2000,
        help="Timesteps per run.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=200,
        help="Number of independent runs per configuration.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Base seed for reproducibility; each run derives its own seed.",
    )
    parser.add_argument(
        "--project",
        type=str,
        default="gambler-dilemma",
        help="Weights & Biases project name.",
    )
    parser.add_argument(
        "--entity",
        type=str,
        default="am893120",
        help="Weights & Biases entity/user name.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    load_dotenv()

    # Hyperparameter grid: 3 epsilons x 2 initial Q-values x 2 alpha types = 12 total runs
    eps_values = [0.0, 0.01, 0.1]
    init_q_values = [0.0, 5.0]
    alpha_types = ["constant", "sample_avg"]

    configs = [
        BanditConfig(eps, init_q, alpha)
        for eps in eps_values
        for init_q in init_q_values
        for alpha in alpha_types
    ]

    # Fail fast if the W&B API key is missing
    if not os.getenv("WANDB_API_KEY"):
        raise SystemExit(
            "WANDB_API_KEY is not set. "
            "Export your key (https://wandb.ai/authorize) and rerun the script."
        )

    # Use a fixed Python PRNG for action selection tie-breaking
    random.seed(args.seed)

    run_experiments(
        configs=configs,
        steps=args.steps,
        runs_per_config=args.runs,
        seed=args.seed,
        project=args.project,
        entity=args.entity,
    )


if __name__ == "__main__":
    main()
