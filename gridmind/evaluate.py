"""Episode rollout and evaluation helpers."""

from __future__ import annotations

from typing import Any, Dict, List, Protocol

import numpy as np

from gridmind.env.microgrid_env import MicrogridEnv


class Policy(Protocol):
    def act(self, obs: np.ndarray) -> int: ...


def run_episode(env: MicrogridEnv, policy: Policy, seed: int) -> Dict[str, Any]:
    """Run one full episode under ``policy`` and return reward + ledger summary."""
    obs, _ = env.reset(seed=seed)
    total_reward = 0.0
    done = False
    while not done:
        action = policy.act(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        done = terminated or truncated
    summary = env.summary()
    summary["return"] = round(total_reward, 3)
    return summary


def evaluate(env: MicrogridEnv, policy: Policy, seeds: List[int]) -> Dict[str, float]:
    """Average a policy's metrics over several day seeds."""
    runs = [run_episode(env, policy, s) for s in seeds]
    keys = runs[0].keys()
    return {k: float(np.mean([r[k] for r in runs])) for k in keys}
