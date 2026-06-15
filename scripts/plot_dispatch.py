#!/usr/bin/env python3
"""Plot a day of microgrid dispatch and the PV P-V curve with the MPP.

Saves a figure to ``docs/dispatch.png``.  Uses the non-interactive Agg backend
so it runs headless.

Usage:
    python scripts/plot_dispatch.py [--policy data/ppo_policy.npz] [--seed 100]
"""

from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from gridmind.control.baseline import DieselPriorityBaseline  # noqa: E402
from gridmind.control.ppo_agent import PPOAgent  # noqa: E402
from gridmind.env.components import PVArray  # noqa: E402
from gridmind.env.microgrid_env import MicrogridEnv  # noqa: E402


def _trace(env: MicrogridEnv, policy, seed: int):
    obs, _ = env.reset(seed=seed)
    soc, pv, load, diesel = [], [], [], []
    done = False
    while not done:
        idx = env.t
        pv.append(float(env._pv_avail_kw[idx]))
        load.append(float(env.profile.load_kw[idx]))
        soc.append(env.battery.soc)
        a = policy.act(obs)
        diesel.append(a / (env.cfg.n_diesel_levels - 1) * env.diesel.rated_kw)
        obs, _, term, trunc, _ = env.step(a)
        done = term or trunc
    return np.array(soc), np.array(pv), np.array(load), np.array(diesel)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="data/ppo_policy.npz")
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--out", default="docs/dispatch.png")
    args = ap.parse_args()

    env = MicrogridEnv(seed=0)
    policy = (
        PPOAgent.load(args.policy)
        if os.path.exists(args.policy)
        else DieselPriorityBaseline()
    )
    soc, pv, load, diesel = _trace(env, policy, args.seed)
    hours = np.arange(len(pv)) * env.profile.dt_h

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(hours, pv, label="PV available (kW)", color="tab:orange")
    ax1.plot(hours, load, label="Load (kW)", color="tab:blue")
    ax1.plot(hours, diesel, label="Diesel (kW)", color="tab:red")
    ax1b = ax1.twinx()
    ax1b.plot(hours, soc, label="Battery SoC", color="tab:green", ls="--")
    ax1b.set_ylabel("SoC")
    ax1.set_xlabel("hour")
    ax1.set_ylabel("power (kW)")
    ax1.set_title("PPO supervisory dispatch over one day")
    ax1.legend(loc="upper left", fontsize=8)

    pvm = PVArray()
    v = np.linspace(0, pvm.voc, 200)
    for g in (1000.0, 600.0, 300.0):
        p = np.array([pvm.array_power(vi, g) for vi in v]) / 1000.0
        ax2.plot(v, p, label=f"{int(g)} W/m^2")
        mpp = pvm.mpp(g)
        ax2.plot(mpp.v, pvm.n_modules * mpp.p / 1000.0, "ko", ms=4)
    ax2.set_xlabel("array voltage (V)")
    ax2.set_ylabel("power (kW)")
    ax2.set_title("PV P-V curve with MPP (perturb & observe target)")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=110)
    print(f"Saved figure -> {args.out}")


if __name__ == "__main__":
    main()
