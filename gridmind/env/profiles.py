"""Synthetic environmental and demand profiles for the microgrid.

Provides deterministic, reproducible day-long profiles for solar irradiance,
electrical load and diesel fuel price.  Real deployments would stream these
from sensors and forecasts; here they are generated from simple physical
shapes plus seeded noise so simulations and CI are fully reproducible.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class ProfileConfig:
    steps_per_day: int = 96          # 15-minute resolution
    peak_irradiance: float = 1000.0  # W/m^2 at solar noon
    sunrise_h: float = 6.0
    sunset_h: float = 18.0
    base_load_kw: float = 5.0
    evening_peak_kw: float = 11.0
    fuel_price_base: float = 1.15    # currency per litre
    cloud_noise: float = 0.12
    load_noise: float = 0.08


def _diurnal_irradiance(hour: float, cfg: ProfileConfig) -> float:
    """Clear-sky irradiance: a half-sine between sunrise and sunset."""
    if hour <= cfg.sunrise_h or hour >= cfg.sunset_h:
        return 0.0
    phase = (hour - cfg.sunrise_h) / (cfg.sunset_h - cfg.sunrise_h)
    return cfg.peak_irradiance * math.sin(math.pi * phase)


def _load_shape(hour: float, cfg: ProfileConfig) -> float:
    """Two-peak daily load: a morning bump and a larger evening peak."""
    morning = math.exp(-((hour - 7.5) ** 2) / (2 * 1.5 ** 2))
    evening = math.exp(-((hour - 19.5) ** 2) / (2 * 2.0 ** 2))
    shape = 0.5 * morning + evening
    return cfg.base_load_kw + (cfg.evening_peak_kw - cfg.base_load_kw) * shape


@dataclass
class DayProfile:
    irradiance: np.ndarray   # W/m^2, shape (steps,)
    load_kw: np.ndarray      # kW, shape (steps,)
    fuel_price: np.ndarray   # currency/litre, shape (steps,)
    dt_h: float

    def __len__(self) -> int:
        return len(self.irradiance)


def generate_day(cfg: ProfileConfig | None = None, seed: int = 0) -> DayProfile:
    """Generate one reproducible day profile.

    Cloud cover multiplies irradiance by a smoothly-varying random factor;
    load gets multiplicative noise; fuel price drifts slowly across the day.
    """
    cfg = cfg or ProfileConfig()
    rng = np.random.default_rng(seed)
    n = cfg.steps_per_day
    dt_h = 24.0 / n
    hours = np.arange(n) * dt_h

    clear = np.array([_diurnal_irradiance(h, cfg) for h in hours])
    # Smooth multiplicative cloud factor in [0.4, 1.0] via filtered noise.
    raw = rng.normal(0.0, 1.0, size=n)
    kernel = np.array([0.25, 0.5, 0.25])
    smooth = np.convolve(raw, kernel, mode="same")
    cloud = np.clip(1.0 - cfg.cloud_noise * np.abs(smooth), 0.4, 1.0)
    irradiance = np.clip(clear * cloud, 0.0, None)

    load = np.array([_load_shape(h, cfg) for h in hours])
    load = load * (1.0 + cfg.load_noise * rng.normal(0.0, 1.0, size=n))
    load = np.clip(load, 0.5, None)

    drift = np.cumsum(rng.normal(0.0, 0.01, size=n))
    fuel_price = cfg.fuel_price_base + 0.05 * np.sin(2 * math.pi * hours / 24.0) + drift
    fuel_price = np.clip(fuel_price, 0.8, None)

    return DayProfile(
        irradiance=irradiance.astype(float),
        load_kw=load.astype(float),
        fuel_price=fuel_price.astype(float),
        dt_h=dt_h,
    )
