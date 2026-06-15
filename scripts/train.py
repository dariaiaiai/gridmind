#!/usr/bin/env python3
"""Train the PPO supervisory controller and save the policy.

Usage:
    python scripts/train.py [--iters N] [--out data/ppo_policy.npz]

Training is fully deterministic given the seeds, so this reproduces the
shipped policy artifact in ``data/ppo_policy.npz``.
"""

from __future__ import annotations

import argparse
import os

from gridmind.control.ppo_agent import PPOAgent, PPOConfig
from gridmind.env.microgrid_env import MicrogridEnv


def main() -> None:
    ap = argparse.ArgumentParser(description="Train GridMind PPO controller")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/ppo_policy.npz")
    args = ap.parse_args()

    env = MicrogridEnv(seed=None)  # rolling day seeds for training diversity
    agent = PPOAgent(
        env.observation_space.shape[0],
        env.action_space.n,
        PPOConfig(seed=args.seed, lr=3e-3, episodes_per_iter=8, epochs=10),
    )

    def log(it: int, ret: float) -> None:
        print(f"iter {it:3d}  mean_return {ret:8.3f}")

    print(f"Training PPO for {args.iters} iterations ...")
    agent.train(env, n_iters=args.iters, log_every=20, logger=log)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    agent.save(args.out)
    print(f"Saved policy -> {args.out}")


if __name__ == "__main__":
    main()
