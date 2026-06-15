"""Physical component models for the off-grid microgrid.

These models provide the power-flow physics the supervisory controller acts
on: a single-diode PV array, a state-of-charge battery with round-trip
efficiency, a diesel genset with a realistic fuel curve, and a load.

Electrical Engineering proof: the PV array uses a single-diode I-V model with
a real maximum power point; the battery enforces C-rate and SoC limits with
charge/discharge efficiency; the diesel genset uses an affine fuel-consumption
curve.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# Thermal voltage of a single silicon cell at 25 degC: kT/q.
_VT_CELL = 0.025852


@dataclass
class PVArray:
    """Single-diode photovoltaic array model.

    The explicit (R_s, R_sh neglected) single-diode equation is used::

        I(V) = Iph - I0 * (exp(V / (n * Vt_module)) - 1)

    where ``Iph`` scales linearly with irradiance.  This yields a concave P-V
    curve with a well-defined maximum power point that the perturb-&-observe
    MPPT in :mod:`gridmind.power.mppt` climbs.
    """

    isc_stp: float = 8.5        # short-circuit current at 1000 W/m^2 (A)
    voc: float = 37.0           # open-circuit voltage (V)
    n_cells: int = 60           # series cells in the module
    ideality: float = 1.3       # diode ideality factor
    n_modules: int = 12         # modules in the array (sets array power)
    irradiance_stp: float = 1000.0  # reference irradiance (W/m^2)

    @property
    def _vt_module(self) -> float:
        return self.ideality * _VT_CELL * self.n_cells

    def _iph(self, irradiance: float) -> float:
        return self.isc_stp * max(0.0, irradiance) / self.irradiance_stp

    def _i0(self, irradiance: float) -> float:
        iph = self._iph(irradiance)
        denom = math.exp(self.voc / self._vt_module) - 1.0
        return iph / denom if denom > 0 else 0.0

    def current(self, v: float, irradiance: float) -> float:
        """Per-module PV current (A) at terminal voltage ``v``."""
        if irradiance <= 0.0:
            return 0.0
        iph = self._iph(irradiance)
        i0 = self._i0(irradiance)
        i = iph - i0 * (math.exp(v / self._vt_module) - 1.0)
        return max(0.0, i)

    def power(self, v: float, irradiance: float) -> float:
        """Per-module PV power (W) at terminal voltage ``v``."""
        return v * self.current(v, irradiance)

    def array_power(self, v: float, irradiance: float) -> float:
        """Total array power (W) = per-module power x number of modules."""
        return self.n_modules * self.power(v, irradiance)

    def mpp(self, irradiance: float, samples: int = 2000) -> "MPPResult":
        """Ground-truth maximum power point by fine scan of the I-V curve."""
        if irradiance <= 0.0:
            return MPPResult(v=0.0, i=0.0, p=0.0)
        best = MPPResult(v=0.0, i=0.0, p=0.0)
        for k in range(1, samples + 1):
            v = self.voc * k / samples
            i = self.current(v, irradiance)
            p = v * i
            if p > best.p:
                best = MPPResult(v=v, i=i, p=p)
        return best

    def available_power(self, irradiance: float) -> float:
        """Array power available to the bus assuming the MPPT holds the MPP."""
        return self.n_modules * self.mpp(irradiance).p

    def available_power_series(
        self, irradiance: np.ndarray, samples: int = 256
    ) -> np.ndarray:
        """Vectorised array MPP power (W) for a series of irradiance values.

        Equivalent to calling :meth:`available_power` per element but evaluated
        as a single broadcast over a shared voltage grid -- used by the
        environment to precompute a day's PV availability cheaply.
        """
        irr = np.asarray(irradiance, dtype=float)
        v_grid = np.linspace(0.0, self.voc, samples)[None, :]  # (1, S)
        iph = (self.isc_stp * np.clip(irr, 0.0, None) / self.irradiance_stp)[:, None]
        denom = math.exp(self.voc / self._vt_module) - 1.0
        i0 = iph / denom if denom > 0 else iph * 0.0
        current = iph - i0 * (np.exp(v_grid / self._vt_module) - 1.0)
        current = np.clip(current, 0.0, None)
        power = v_grid * current  # (T, S) per-module power
        return self.n_modules * power.max(axis=1)


@dataclass
class MPPResult:
    v: float
    i: float
    p: float


@dataclass
class Battery:
    """Lithium battery with state of charge, efficiency and C-rate limits."""

    capacity_kwh: float = 48.0       # usable energy capacity
    soc: float = 0.5                 # state of charge in [soc_min, soc_max]
    soc_min: float = 0.15
    soc_max: float = 0.95
    charge_eff: float = 0.96
    discharge_eff: float = 0.96
    max_c_rate: float = 0.5          # max (dis)charge power = c_rate * capacity

    @property
    def max_power_kw(self) -> float:
        return self.max_c_rate * self.capacity_kwh

    def energy_kwh(self) -> float:
        return self.soc * self.capacity_kwh

    def headroom_charge_kw(self, dt_h: float) -> float:
        """Max charging power (kW) accepted this step without exceeding soc_max."""
        room_kwh = (self.soc_max - self.soc) * self.capacity_kwh
        # Energy stored = p * dt * charge_eff, so p_max = room / (dt * eff).
        p_cap = room_kwh / (dt_h * self.charge_eff) if dt_h > 0 else 0.0
        return max(0.0, min(self.max_power_kw, p_cap))

    def headroom_discharge_kw(self, dt_h: float) -> float:
        """Max discharging power (kW) deliverable without going below soc_min."""
        avail_kwh = (self.soc - self.soc_min) * self.capacity_kwh
        # Energy delivered to bus = stored * eff, so p_max = avail * eff / dt.
        p_cap = avail_kwh * self.discharge_eff / dt_h if dt_h > 0 else 0.0
        return max(0.0, min(self.max_power_kw, p_cap))

    def step(self, power_kw: float, dt_h: float) -> float:
        """Apply a (dis)charge power for ``dt_h`` hours and update SoC.

        Convention: ``power_kw > 0`` charges the battery (power drawn from the
        bus), ``power_kw < 0`` discharges it (power delivered to the bus).  The
        request is clamped to the available headroom.

        Returns
        -------
        float
            The *actual* bus power exchanged (kW, charge positive), after
            clamping.
        """
        if power_kw >= 0.0:
            p = min(power_kw, self.headroom_charge_kw(dt_h))
            self.soc += (p * dt_h * self.charge_eff) / self.capacity_kwh
            return p
        else:
            p = min(-power_kw, self.headroom_discharge_kw(dt_h))
            self.soc -= (p * dt_h / self.discharge_eff) / self.capacity_kwh
            return -p

    def clamp_soc(self) -> None:
        self.soc = max(self.soc_min, min(self.soc_max, self.soc))


@dataclass
class DieselGenerator:
    """Diesel genset with an affine fuel-consumption curve.

    Fuel rate (litres/hour) is modelled as the standard no-load + linear-load
    relation::

        fuel_lph = a * P_rated + b * P_out      (P_out > 0)

    which captures the substantial idle consumption that makes running a genset
    at light load inefficient -- the inefficiency the controller learns to
    avoid.
    """

    rated_kw: float = 16.0
    a: float = 0.08   # no-load coefficient (L/h per rated kW)
    b: float = 0.25   # marginal fuel use (L/h per kW delivered)
    min_loading: float = 0.0  # minimum load fraction when ON

    def fuel_lph(self, power_kw: float) -> float:
        """Fuel consumption (litres/hour) to deliver ``power_kw``."""
        if power_kw <= 0.0:
            return 0.0
        p = min(power_kw, self.rated_kw)
        return self.a * self.rated_kw + self.b * p

    def dispatch(self, power_kw: float, dt_h: float) -> "DieselResult":
        """Deliver ``power_kw`` for ``dt_h`` hours; return power and fuel used."""
        p = max(0.0, min(power_kw, self.rated_kw))
        fuel_l = self.fuel_lph(p) * dt_h if p > 0.0 else 0.0
        return DieselResult(power_kw=p, fuel_l=fuel_l)


@dataclass
class DieselResult:
    power_kw: float
    fuel_l: float


@dataclass
class Load:
    """Electrical load (kW) -- a thin wrapper used by the environment."""

    base_kw: float = 6.0

    def demand(self, value_kw: float) -> float:
        return max(0.0, value_kw)
