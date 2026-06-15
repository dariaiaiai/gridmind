"""Environmental and energy metrics for the microgrid.

Environmental Engineering proof: this module turns raw dispatch results into
the emissions and renewable-penetration figures that justify the project --
CO2 emissions from diesel combustion, renewable fraction of energy served,
fuel saved versus a baseline, and unmet load.

References
----------
* Diesel CO2 factor: burning 1 litre of diesel emits ~2.68 kg of CO2
  (IPCC / DEFRA emission factors; diesel density ~0.835 kg/L, carbon content
  ~86.2%, oxidised to CO2 at 44/12).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

# kg CO2 per litre of diesel combusted (well-established emission factor).
CO2_KG_PER_LITRE_DIESEL = 2.68


@dataclass
class EnergyLedger:
    """Accumulates per-step energy flows over an episode and derives metrics.

    All energies are in kWh; the caller adds one entry per control step.
    """

    pv_to_load_kwh: float = 0.0
    pv_to_batt_kwh: float = 0.0
    pv_curtailed_kwh: float = 0.0
    batt_to_load_kwh: float = 0.0
    diesel_to_load_kwh: float = 0.0
    diesel_to_batt_kwh: float = 0.0
    unmet_load_kwh: float = 0.0
    load_demand_kwh: float = 0.0
    diesel_fuel_l: float = 0.0
    steps: int = 0
    _diesel_runtime_h: float = 0.0

    def add_step(
        self,
        dt_h: float,
        *,
        pv_to_load: float,
        pv_to_batt: float,
        pv_curtailed: float,
        batt_to_load: float,
        diesel_to_load: float,
        diesel_to_batt: float,
        unmet: float,
        demand: float,
        fuel_l: float,
    ) -> None:
        """Record one control step (powers in kW; converted to kWh internally)."""
        self.pv_to_load_kwh += pv_to_load * dt_h
        self.pv_to_batt_kwh += pv_to_batt * dt_h
        self.pv_curtailed_kwh += pv_curtailed * dt_h
        self.batt_to_load_kwh += batt_to_load * dt_h
        self.diesel_to_load_kwh += diesel_to_load * dt_h
        self.diesel_to_batt_kwh += diesel_to_batt * dt_h
        self.unmet_load_kwh += unmet * dt_h
        self.load_demand_kwh += demand * dt_h
        self.diesel_fuel_l += fuel_l
        if (diesel_to_load + diesel_to_batt) > 0:
            self._diesel_runtime_h += dt_h
        self.steps += 1

    # --- derived environmental metrics ------------------------------------

    @property
    def diesel_energy_kwh(self) -> float:
        return self.diesel_to_load_kwh + self.diesel_to_batt_kwh

    @property
    def pv_energy_kwh(self) -> float:
        return self.pv_to_load_kwh + self.pv_to_batt_kwh

    @property
    def served_load_kwh(self) -> float:
        return self.pv_to_load_kwh + self.batt_to_load_kwh + self.diesel_to_load_kwh

    @property
    def co2_kg(self) -> float:
        """Total CO2 emissions (kg) from diesel combustion this episode."""
        return co2_from_diesel(self.diesel_fuel_l)

    @property
    def renewable_fraction(self) -> float:
        """Fraction of *served* load energy supplied from PV (incl. via battery).

        Battery throughput is attributed to renewables because, in this
        islanded design, the only charging source other than PV surplus is the
        genset; we credit battery-to-load energy net of any diesel-charged
        portion.
        """
        served = self.served_load_kwh
        if served <= 0:
            return 0.0
        # Renewable share of battery-to-load energy, by charging mix.
        charged = self.pv_to_batt_kwh + self.diesel_to_batt_kwh
        renew_batt_share = (self.pv_to_batt_kwh / charged) if charged > 0 else 1.0
        renewable_served = self.pv_to_load_kwh + self.batt_to_load_kwh * renew_batt_share
        return renewable_served / served

    @property
    def unmet_fraction(self) -> float:
        if self.load_demand_kwh <= 0:
            return 0.0
        return self.unmet_load_kwh / self.load_demand_kwh

    @property
    def diesel_runtime_h(self) -> float:
        return self._diesel_runtime_h

    def summary(self) -> Dict[str, float]:
        return {
            "load_demand_kwh": round(self.load_demand_kwh, 3),
            "served_load_kwh": round(self.served_load_kwh, 3),
            "pv_energy_kwh": round(self.pv_energy_kwh, 3),
            "diesel_energy_kwh": round(self.diesel_energy_kwh, 3),
            "diesel_fuel_l": round(self.diesel_fuel_l, 3),
            "co2_kg": round(self.co2_kg, 3),
            "renewable_fraction": round(self.renewable_fraction, 4),
            "unmet_load_kwh": round(self.unmet_load_kwh, 3),
            "unmet_fraction": round(self.unmet_fraction, 4),
            "diesel_runtime_h": round(self.diesel_runtime_h, 2),
        }


def co2_from_diesel(litres: float) -> float:
    """CO2 emissions (kg) from combusting ``litres`` of diesel."""
    return max(0.0, litres) * CO2_KG_PER_LITRE_DIESEL


def renewable_fraction(renewable_kwh: float, total_served_kwh: float) -> float:
    """Renewable energy fraction = renewable / total served (clamped to [0, 1])."""
    if total_served_kwh <= 0:
        return 0.0
    return max(0.0, min(1.0, renewable_kwh / total_served_kwh))


def fuel_saved(baseline_litres: float, controller_litres: float) -> float:
    """Litres of diesel saved by the controller relative to the baseline."""
    return baseline_litres - controller_litres


def co2_saved(baseline_litres: float, controller_litres: float) -> float:
    """kg of CO2 avoided by the controller relative to the baseline."""
    return co2_from_diesel(baseline_litres) - co2_from_diesel(controller_litres)


def compare(baseline: Dict[str, float], controller: Dict[str, float]) -> Dict[str, float]:
    """Build a comparison dict (savings + percentage) from two summaries."""
    fuel_l_saved = fuel_saved(baseline["diesel_fuel_l"], controller["diesel_fuel_l"])
    co2_kg_saved = co2_saved(baseline["diesel_fuel_l"], controller["diesel_fuel_l"])
    pct = (
        100.0 * fuel_l_saved / baseline["diesel_fuel_l"]
        if baseline["diesel_fuel_l"] > 0
        else 0.0
    )
    return {
        "fuel_saved_l": round(fuel_l_saved, 3),
        "co2_saved_kg": round(co2_kg_saved, 3),
        "fuel_saved_pct": round(pct, 2),
        "renewable_fraction_gain": round(
            controller["renewable_fraction"] - baseline["renewable_fraction"], 4
        ),
    }
