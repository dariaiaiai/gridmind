# GridMind — RL supervisory control for off-grid solar · battery · diesel microgrids

[![CI](https://github.com/dariaiaiai/gridmind/actions/workflows/ci.yml/badge.svg)](https://github.com/dariaiaiai/gridmind/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11-blue.svg)](pyproject.toml)

GridMind is a reinforcement-learning **supervisory controller** for off-grid
**renewable-energy microgrids** — solar PV, battery storage and a diesel genset.
It pairs real **power-electronics** (a perturb-&-observe **MPPT**) and a
**MODBUS-RTU** edge layer for Raspberry-Pi deployment with a from-scratch **PPO**
agent that cuts **diesel fuel use and CO₂ emissions** by shifting load onto solar
and storage.

## Overview

Off-grid and weak-grid communities often run on diesel. GridMind models a
**solar–battery–diesel microgrid** as a control plant and learns a dispatch
policy that maximises **renewable penetration** and minimises **fuel and
emissions** while keeping the load served. The project spans **Environmental
Engineering** (emissions/renewable-fraction accounting), **Electrical
Engineering** (PV power-electronics, MPPT, battery power flow), **Systems &
Technology Engineering** (closed-loop supervisory control), **Computer /
Embedded Engineering** (MODBUS-RTU edge control loop) and **Machine Learning**
(PPO). Everything runs hardware-free on a laptop and in CI; Raspberry-Pi edge
deployment is documented and exercised through the same code path.

## System Architecture

```mermaid
flowchart LR
    SUN[Solar irradiance] --> PV[PV array<br/>single-diode I-V]
    PV --> MPPT[Perturb & Observe MPPT]
    MPPT --> BUS((DC bus))
    BUS <--> BATT[Battery SoC]
    DSL[Diesel genset] --> BUS
    BUS --> LOAD[Load]
    BUS -- sensors --> MB[MODBUS-RTU edge bridge]
    BATT -- SoC --> MB
    MB -- observation --> RL[PPO supervisory agent]
    RL -- diesel setpoint --> MB
    MB -- setpoint --> DSL
```

Subsystems are labelled with the discipline they demonstrate; the full block
diagram, control-loop description and a dispatch plot are in
[`docs/architecture.md`](docs/architecture.md).

## Environmental Engineering

Renewable-microgrid framing and emissions accounting live in
[`gridmind/metrics.py`](gridmind/metrics.py):

- **CO₂ emissions** from diesel combustion using the established
  **2.68 kg CO₂ / litre** diesel emission factor.
- **Renewable fraction** of served load (PV direct + PV-charged battery), and
  **fuel / CO₂ saved** versus the diesel-priority baseline.
- An `EnergyLedger` that books directed energy flows (PV→load, PV→battery,
  battery→load, diesel→load, curtailment, unmet load) every control step.

The learned controller raises the renewable fraction from **~0.37 to ~0.64** and
avoids **~89 kg CO₂/day** versus the baseline (see [Results](#results)).

## Electrical Engineering

Power-electronics and power-flow models:

- **Perturb-&-observe MPPT** in [`gridmind/power/mppt.py`](gridmind/power/mppt.py)
  — a real hill-climbing maximum-power-point tracker that climbs the PV P–V
  curve; verified to converge to the true MPP across irradiance levels.
- A **single-diode PV array I-V model** with a genuine maximum power point in
  [`gridmind/env/components.py`](gridmind/env/components.py).
- **Battery** charge/discharge **power flow** with round-trip efficiency, C-rate
  and state-of-charge limits, and an **affine diesel fuel curve**.
- A **MODBUS register map** with fixed-point sensor scaling.

## Systems Engineering

The closed-loop supervisory **control system** is the gymnasium environment in
[`gridmind/env/microgrid_env.py`](gridmind/env/microgrid_env.py): it ties the
plant (PV ↔ battery ↔ diesel ↔ load) to the controller through an observation →
decision → dispatch → accounting loop, with the MODBUS edge bridge mediating
sensor reads and setpoint writes. The architecture and control loop are
documented in [`docs/architecture.md`](docs/architecture.md).

## Embedded / Computer Engineering

The **MODBUS-RTU edge bridge**
([`gridmind/edge/modbus_bridge.py`](gridmind/edge/modbus_bridge.py)) models the
Raspberry-Pi field controller:

- A MODBUS **holding-register map** for sensor telemetry and control setpoints,
  served in-process by a simulated `pymodbus` slave (real RS-485 on hardware).
- Wire-level **MODBUS-RTU framing** with a hand-written **CRC-16/MODBUS**
  (validated against the canonical `0x4B37` check value).
- A fixed-cadence real-time control loop (`gridmind edge`) that performs a full
  sensor-read → policy → setpoint-write register round-trip each step.

## Machine Learning

A compact **PPO** (Proximal Policy Optimization) agent implemented from scratch
in NumPy ([`gridmind/control/ppo_agent.py`](gridmind/control/ppo_agent.py)):
two-layer tanh MLP policy/value networks, **Generalized Advantage Estimation**,
the clipped surrogate objective, an entropy bonus and a hand-written **Adam**
optimizer. The analytic back-propagation is validated by a **numerical
gradient-check** in the test-suite.

## Build & Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Compare the trained PPO controller against the diesel-priority baseline
python scripts/simulate.py --days 7

# Run the MODBUS-RTU edge control-loop demonstration
python scripts/run_edge.py --steps 12

# (Optional) retrain the policy — fully deterministic, ~6 s
python scripts/train.py --iters 200 --out data/ppo_policy.npz

# (Optional) render the dispatch + P-V curve figure
python scripts/plot_dispatch.py
```

A trained policy ships in [`data/ppo_policy.npz`](data/ppo_policy.npz), so
`simulate` works out of the box.

## Testing

```bash
ruff check .
pytest -q
```

The suite (33 tests) covers the MPPT convergence and P&O law, PV/battery/diesel
component physics, the environment dynamics and energy balance, the MODBUS
framing/CRC and register round-trips, the emissions metrics, a **numerical
gradient-check** of the PPO back-propagation, and a regression test that the
**shipped policy beats the baseline on held-out days**. CI runs lint + tests on
Python 3.10 and 3.11.

## Results

Day-long dispatch over held-out synthetic days (PPO controller vs. rule-based
diesel-priority baseline):

| Controller | Diesel fuel (L) | CO₂ (kg) | Renewable fraction | Unmet load (kWh) |
|---|---:|---:|---:|---:|
| Diesel-priority baseline | 51.8 | 138.7 | 0.37 | 0.00 |
| **PPO supervisory controller** | **18.4** | **49.3** | **0.64** | **0.00** |

**≈ 64 % less diesel, ≈ 89 kg CO₂/day avoided, renewable fraction +0.28, zero
unmet load.** Reproduce with `python scripts/simulate.py --days 7`.

---

*Hardware-free by design: the microgrid plant, MODBUS-RTU device and PPO training
all run on a laptop and in CI. Raspberry-Pi / RS-485 edge deployment is the
documented field target.*
