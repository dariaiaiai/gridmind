"""GridMind command-line interface: ``gridmind {train,simulate,edge}``."""

from __future__ import annotations

import argparse
import os
from typing import List, Optional

from gridmind.control.baseline import DieselPriorityBaseline
from gridmind.control.ppo_agent import PPOAgent, PPOConfig
from gridmind.edge.modbus_bridge import ModbusBridge, SensorSample, read_holding_request
from gridmind.env.microgrid_env import MicrogridEnv
from gridmind.evaluate import evaluate
from gridmind.metrics import compare


def _cmd_train(args: argparse.Namespace) -> None:
    env = MicrogridEnv(seed=None)
    agent = PPOAgent(
        env.observation_space.shape[0],
        env.action_space.n,
        PPOConfig(seed=args.seed),
    )
    agent.train(env, n_iters=args.iters, logger=lambda it, r: print(f"iter {it:3d}  {r:8.3f}"))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    agent.save(args.out)
    print(f"Saved policy -> {args.out}")


def _cmd_simulate(args: argparse.Namespace) -> None:
    env = MicrogridEnv(seed=0)
    seeds = list(range(args.start_seed, args.start_seed + args.days))
    bl = evaluate(env, DieselPriorityBaseline(), seeds)
    if os.path.exists(args.policy):
        rl = evaluate(env, PPOAgent.load(args.policy), seeds)
        name = "PPO controller"
    else:
        rl, name = bl, "PPO (untrained)"
    print(f"{'controller':<16}{'fuel(L)':>10}{'CO2(kg)':>10}{'renew':>9}{'unmet':>9}")
    for label, m in (("diesel-priority", bl), (name, rl)):
        print(f"{label:<16}{m['diesel_fuel_l']:>10.2f}{m['co2_kg']:>10.1f}"
              f"{m['renewable_fraction']:>9.3f}{m['unmet_load_kwh']:>9.3f}")
    cmp = compare(bl, rl)
    print(f"Saved {cmp['fuel_saved_l']:.1f} L ({cmp['fuel_saved_pct']:.1f}%), "
          f"{cmp['co2_saved_kg']:.1f} kg CO2 avoided.")


def _cmd_edge(args: argparse.Namespace) -> None:
    """Run a short closed-loop control demo through the MODBUS-RTU bridge."""
    env = MicrogridEnv(seed=args.seed)
    bridge = ModbusBridge(slave_id=1)
    policy = (
        PPOAgent.load(args.policy)
        if os.path.exists(args.policy)
        else DieselPriorityBaseline()
    )
    obs, _ = env.reset(seed=args.seed)

    frame = read_holding_request(slave=1, address=0, count=6)
    print(f"Example MODBUS-RTU read request (FC3): {frame.hex(' ')}")
    print(f"{'step':>4} {'pv_kw':>7} {'soc':>6} {'load_kw':>8} {'diesel_lvl':>11} {'fuel_L':>8}")

    for step in range(args.steps):
        idx = env.t
        irr = float(env.profile.irradiance[idx])
        mpp = env.pv.mpp(irr)
        pv_kw = float(env._pv_avail_kw[idx])
        load_kw = float(env.profile.load_kw[idx])

        # device -> registers -> controller (MODBUS read)
        bridge.publish_sensors(SensorSample(
            pv_voltage=mpp.v, pv_current=mpp.i * env.pv.n_modules,
            pv_power=pv_kw * 1000.0, soc=env.battery.soc,
            load_w=load_kw * 1000.0, irradiance=irr,
        ))
        sensors = bridge.read_sensors()

        action = policy.act(obs)
        diesel_power = action / (env.cfg.n_diesel_levels - 1) * env.diesel.rated_kw * 1000.0
        bridge.write_setpoints(action, diesel_power)  # controller -> registers (MODBUS write)

        obs, _, term, trunc, info = env.step(action)
        print(f"{step:>4} {pv_kw:>7.2f} {sensors['soc']:>6.2f} {load_kw:>8.2f} "
              f"{action:>11d} {info['fuel_l']:>8.3f}")
        if term or trunc:
            break
    print("Edge control loop complete (MODBUS register round-trip per step).")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="gridmind", description="Off-grid microgrid RL controller")
    sub = p.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="train the PPO controller")
    t.add_argument("--iters", type=int, default=200)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--out", default="data/ppo_policy.npz")
    t.set_defaults(func=_cmd_train)

    s = sub.add_parser("simulate", help="compare PPO vs baseline over synthetic days")
    s.add_argument("--policy", default="data/ppo_policy.npz")
    s.add_argument("--days", type=int, default=5)
    s.add_argument("--start-seed", type=int, default=100)
    s.set_defaults(func=_cmd_simulate)

    e = sub.add_parser("edge", help="run the MODBUS-RTU edge control loop demo")
    e.add_argument("--policy", default="data/ppo_policy.npz")
    e.add_argument("--steps", type=int, default=12)
    e.add_argument("--seed", type=int, default=0)
    e.set_defaults(func=_cmd_edge)
    return p


def main(argv: Optional[List[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
