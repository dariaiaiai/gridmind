# GridMind Architecture

GridMind is a supervisory control system for an off-grid **solar–battery–diesel
microgrid**. It couples a physical plant model, an inner power-electronics MPPT
loop, a reinforcement-learning supervisory controller, and a MODBUS-RTU edge
layer that mirrors a Raspberry-Pi field deployment.

## Block diagram

```mermaid
flowchart LR
    subgraph Plant["Microgrid plant (physics)"]
        SUN[Solar irradiance] --> PV[PV array<br/>single-diode I-V]
        PV -->|operating point| MPPT[Perturb & Observe MPPT<br/>power/mppt.py]
        MPPT -->|max power| BUS((DC bus))
        BUS <--> BATT[Battery<br/>SoC, C-rate, eff.]
        DSL[Diesel genset<br/>affine fuel curve] --> BUS
        BUS --> LOAD[Load demand]
    end

    subgraph Edge["Edge controller (Raspberry Pi)"]
        MB[MODBUS-RTU bridge<br/>edge/modbus_bridge.py]
    end

    subgraph Supervisor["Supervisory control"]
        RL[PPO agent<br/>control/ppo_agent.py]
        BASE[Diesel-priority baseline<br/>control/baseline.py]
    end

    BUS -- sensors --> MB
    BATT -- SoC --> MB
    MB -- observation --> RL
    RL -- diesel setpoint --> MB
    MB -- setpoint --> DSL
    MET[Metrics & emissions ledger<br/>metrics.py] -. CO2, fuel, renewable .- BUS
```

## Control loop

Each control step (15-minute resolution, 96 steps/day):

1. **Sense.** The plant exposes PV voltage/current/power, battery SoC, load and
   irradiance. On hardware these are read over MODBUS-RTU holding registers; in
   simulation `edge/modbus_bridge.py` serves the same register map in-process.
2. **Decide.** The supervisory controller observes
   `[soc, pv_available, load, sin(hour), cos(hour), fuel_price]` and selects a
   discrete diesel-genset setpoint (0–100 % of rated, 5 levels).
3. **Dispatch.** The environment resolves the instantaneous power balance:
   PV serves load first (held at its maximum power point by the inner P&O MPPT),
   surplus charges the battery, deficits discharge the battery, and diesel makes
   up the remainder. Unmet load is penalised.
4. **Account.** `metrics.py` books directed energy flows and derives diesel fuel,
   CO₂ emissions, renewable fraction and unmet load.

## Subsystems and the engineering disciplines they demonstrate

| Subsystem | Module | Discipline |
|---|---|---|
| Perturb-&-observe MPPT, PV I-V model | `power/mppt.py`, `env/components.py` | Electrical Engineering (power electronics) |
| CO₂ / renewable-fraction / fuel metrics | `metrics.py` | Environmental Engineering |
| Closed-loop supervisory controller, plant env | `env/microgrid_env.py` | Systems & Technology Engineering |
| MODBUS-RTU edge bridge, real-time loop | `edge/modbus_bridge.py` | Computer / Embedded Engineering |
| PPO reinforcement-learning agent | `control/ppo_agent.py` | Machine Learning |

## Raspberry-Pi edge deployment (documented target)

In the field, the supervisory policy runs on a Raspberry Pi acting as a MODBUS
master on an RS-485 bus. Sensor nodes and the genset/battery inverters expose the
holding-register map in `edge/modbus_bridge.py`; the Pi reads sensors, evaluates
the policy and writes diesel/battery setpoints on a fixed real-time cadence. The
same code path is exercised host-side by `gridmind edge` and in CI, so no
hardware is required to run or test it.

![PPO dispatch and PV P-V curve](dispatch.png)
