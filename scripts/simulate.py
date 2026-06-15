#!/usr/bin/env python3
"""Run a day-long microgrid simulation: PPO controller vs rule-based baseline.

Usage:
    python scripts/simulate.py [--policy data/ppo_policy.npz] [--days 5]

Loads the shipped PPO policy, runs it and the diesel-priority baseline over a
set of synthetic days, and prints a comparison table of diesel fuel used, CO2
emissions, renewable fraction and unmet load.
"""

from __future__ import annotations

import argparse
import os

from gridmind.control.baseline import DieselPriorityBaseline
from gridmind.control.ppo_agent import PPOAgent
from gridmind.env.microgrid_env import MicrogridEnv
from gridmind.evaluate import evaluate
from gridmind.metrics import compare


def _row(name: str, m: dict) -> str:
    return (
        f"{name:<16} {m['diesel_fuel_l']:>10.2f} {m['co2_kg']:>11.1f} "
        f"{m['renewable_fraction']:>11.3f} {m['unmet_load_kwh']:>11.3f} "
        f"{m['return']:>9.2f}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Simulate GridMind microgrid")
    ap.add_argument("--policy", default="data/ppo_policy.npz")
    ap.add_argument("--days", type=int, default=5)
    ap.add_argument("--start-seed", type=int, default=100)
    args = ap.parse_args()

    env = MicrogridEnv(seed=0)
    seeds = list(range(args.start_seed, args.start_seed + args.days))

    baseline = DieselPriorityBaseline()
    bl = evaluate(env, baseline, seeds)

    if os.path.exists(args.policy):
        agent = PPOAgent.load(args.policy)
        rl = evaluate(env, agent, seeds)
        controller_name = "PPO controller"
    else:
        print(f"[warn] policy {args.policy} not found; train with scripts/train.py")
        rl = bl
        controller_name = "PPO (untrained)"

    header = (
        f"{'controller':<16} {'fuel (L)':>10} {'CO2 (kg)':>11} "
        f"{'renew frac':>11} {'unmet kWh':>11} {'return':>9}"
    )
    print(f"\nMicrogrid dispatch over {args.days} synthetic days (seeds {seeds[0]}..{seeds[-1]})")
    print("-" * len(header))
    print(header)
    print("-" * len(header))
    print(_row("diesel-priority", bl))
    print(_row(controller_name, rl))
    print("-" * len(header))

    cmp = compare(bl, rl)
    print(
        f"\nSavings vs baseline: {cmp['fuel_saved_l']:.2f} L diesel "
        f"({cmp['fuel_saved_pct']:.1f}%), {cmp['co2_saved_kg']:.1f} kg CO2 avoided, "
        f"renewable fraction +{cmp['renewable_fraction_gain']:.3f}."
    )


if __name__ == "__main__":
    main()
