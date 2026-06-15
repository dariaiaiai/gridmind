"""Gymnasium environment for an off-grid solar-battery-diesel microgrid.

Systems & Technology Engineering proof: this is the closed-loop supervisory
control plant.  Each step the controller observes the microgrid state (battery
state of charge, available PV power, load, time of day, fuel price) and chooses
a diesel-genset setpoint; the environment resolves the power balance through
PV -> battery -> diesel dispatch, books the energy/emissions ledger, and
returns a reward that trades off fuel cost, CO2 and unmet load.

The PV array is assumed to be held at its maximum power point by the inner
perturb-&-observe MPPT loop (:mod:`gridmind.power.mppt`); the supervisory agent
acts on top of that.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from gridmind.env.components import Battery, DieselGenerator, Load, PVArray
from gridmind.env.profiles import DayProfile, ProfileConfig, generate_day
from gridmind.metrics import EnergyLedger, co2_from_diesel


@dataclass
class EnvConfig:
    n_diesel_levels: int = 5         # discrete genset setpoints {0 .. rated}
    carbon_price: float = 0.10       # currency per kg CO2 (explicit emissions cost)
    voll: float = 8.0                # value of lost load (currency per kWh unmet)
    reward_scale: float = 0.1        # keep returns in a friendly numeric range
    pv_ref_kw: float = 14.0          # normalisation references for observations
    load_ref_kw: float = 12.0
    price_ref: float = 1.15


class MicrogridEnv(gym.Env):
    """A day-long episodic microgrid dispatch environment.

    Observation (Box, float32, shape (6,)):
        [soc_norm, pv_avail_norm, load_norm, sin(hour), cos(hour), price_norm]
    Action (Discrete(n_diesel_levels)):
        diesel setpoint fraction in {0, 1/(n-1), ..., 1} of rated power.
    Reward:
        -reward_scale * (fuel_cost + carbon_cost + unmet_cost) per step.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        profile_cfg: Optional[ProfileConfig] = None,
        env_cfg: Optional[EnvConfig] = None,
        pv: Optional[PVArray] = None,
        battery: Optional[Battery] = None,
        diesel: Optional[DieselGenerator] = None,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.profile_cfg = profile_cfg or ProfileConfig()
        self.cfg = env_cfg or EnvConfig()
        # 56 modules of ~250 W -> ~14 kW peak array, sized to a ~6.5 kW mean load.
        self.pv = pv or PVArray(n_modules=56)
        self.battery = battery or Battery()
        self.diesel = diesel or DieselGenerator(rated_kw=16.0)
        self.load = Load()

        self._rng_seed = seed
        self._episode_seed = seed if seed is not None else 0

        self.action_space = spaces.Discrete(self.cfg.n_diesel_levels)
        high = np.array([1.0, 3.0, 3.0, 1.0, 1.0, 3.0], dtype=np.float32)
        low = np.array([0.0, 0.0, 0.0, -1.0, -1.0, 0.0], dtype=np.float32)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

        self.profile: DayProfile = generate_day(self.profile_cfg, self._episode_seed)
        self._pv_avail_kw = self.pv.available_power_series(self.profile.irradiance) / 1000.0
        self.t = 0
        self.ledger = EnergyLedger()
        self._init_soc = self.battery.soc

    # ------------------------------------------------------------------ gym API
    def reset(
        self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            self._episode_seed = seed
        elif self._rng_seed is None:
            self._episode_seed += 1  # roll the profile for training diversity
        super().reset(seed=self._episode_seed)
        self.profile = generate_day(self.profile_cfg, self._episode_seed)
        self._pv_avail_kw = self.pv.available_power_series(self.profile.irradiance) / 1000.0
        self.battery.soc = self._init_soc
        self.t = 0
        self.ledger = EnergyLedger()
        return self._obs(), {}

    def step(
        self, action: int
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        action = int(action)
        dt = self.profile.dt_h
        load = float(self.profile.load_kw[self.t])
        price = float(self.profile.fuel_price[self.t])

        pv_avail = float(self._pv_avail_kw[self.t])  # precomputed MPP power (kW)
        frac = action / (self.cfg.n_diesel_levels - 1)
        p_diesel = frac * self.diesel.rated_kw

        flows = self._dispatch(pv_avail, p_diesel, load, dt)
        fuel = self.diesel.dispatch(flows["diesel_used"], dt)

        self.ledger.add_step(
            dt,
            pv_to_load=flows["pv_to_load"],
            pv_to_batt=flows["pv_to_batt"],
            pv_curtailed=flows["pv_curtailed"],
            batt_to_load=flows["batt_to_load"],
            diesel_to_load=flows["diesel_to_load"],
            diesel_to_batt=flows["diesel_to_batt"],
            unmet=flows["unmet"],
            demand=load,
            fuel_l=fuel.fuel_l,
        )

        fuel_cost = fuel.fuel_l * price
        carbon_cost = co2_from_diesel(fuel.fuel_l) * self.cfg.carbon_price
        unmet_cost = flows["unmet"] * dt * self.cfg.voll
        reward = -self.cfg.reward_scale * (fuel_cost + carbon_cost + unmet_cost)

        self.t += 1
        terminated = False
        truncated = self.t >= len(self.profile)
        info = {
            "fuel_l": fuel.fuel_l,
            "unmet_kwh": flows["unmet"] * dt,
            "soc": self.battery.soc,
            "pv_avail_kw": pv_avail,
        }
        if truncated:
            info["episode_summary"] = self.ledger.summary()
        return self._obs(), float(reward), terminated, truncated, info

    # --------------------------------------------------------------- internals
    def _dispatch(
        self, pv_avail: float, p_diesel: float, load: float, dt: float
    ) -> Dict[str, float]:
        """Resolve the instantaneous power balance into directed energy flows."""
        pv_to_load = min(pv_avail, load)
        diesel_to_load = min(p_diesel, max(0.0, load - pv_avail))
        pv_surplus = pv_avail - pv_to_load

        net = pv_avail + p_diesel - load
        pv_to_batt = diesel_to_batt = pv_curtailed = 0.0
        batt_to_load = unmet = 0.0

        if net >= 0.0:
            charge_req = net
            actual_charge = self.battery.step(+charge_req, dt)  # kW into battery
            pv_to_batt = min(pv_surplus, actual_charge)
            diesel_to_batt = actual_charge - pv_to_batt
            pv_curtailed = pv_surplus - pv_to_batt
        else:
            deficit = -net
            bus = self.battery.step(-deficit, dt)  # negative => kW to bus
            batt_to_load = -bus
            unmet = max(0.0, deficit - batt_to_load)

        diesel_used = diesel_to_load + diesel_to_batt
        return {
            "pv_to_load": pv_to_load,
            "pv_to_batt": pv_to_batt,
            "pv_curtailed": pv_curtailed,
            "batt_to_load": batt_to_load,
            "diesel_to_load": diesel_to_load,
            "diesel_to_batt": diesel_to_batt,
            "diesel_used": diesel_used,
            "unmet": unmet,
        }

    def _obs(self) -> np.ndarray:
        idx = min(self.t, len(self.profile) - 1)
        load = float(self.profile.load_kw[idx])
        price = float(self.profile.fuel_price[idx])
        pv_avail = float(self._pv_avail_kw[idx])
        soc_norm = (self.battery.soc - self.battery.soc_min) / (
            self.battery.soc_max - self.battery.soc_min
        )
        hour = (idx * self.profile.dt_h) % 24.0
        angle = 2.0 * np.pi * hour / 24.0
        return np.array(
            [
                np.clip(soc_norm, 0.0, 1.0),
                pv_avail / self.cfg.pv_ref_kw,
                load / self.cfg.load_ref_kw,
                np.sin(angle),
                np.cos(angle),
                price / self.cfg.price_ref,
            ],
            dtype=np.float32,
        )

    def summary(self) -> Dict[str, float]:
        return self.ledger.summary()
