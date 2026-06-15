"""Rule-based baseline controllers for comparison against the RL agent.

The headline baseline is a classic *diesel-priority* dispatch: whenever load
exceeds available PV, run the genset to cover the deficit at the smallest
setpoint that meets it, and never strategically discharge the battery to
displace fuel.  This is a common, robust, but fuel-hungry operating policy --
exactly the inefficiency the learned supervisory controller is meant to beat.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from gridmind.env.microgrid_env import EnvConfig


@dataclass
class DieselPriorityBaseline:
    """Cover any PV deficit with diesel; treat the battery as a passive buffer.

    The policy only needs the (normalised) observation: it reconstructs the
    available PV and load in kW and selects the lowest discrete diesel setpoint
    whose power covers ``load - pv``.
    """

    n_levels: int = 5
    rated_kw: float = 16.0
    cfg: EnvConfig = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.cfg is None:
            self.cfg = EnvConfig(n_diesel_levels=self.n_levels)

    def act(self, obs: np.ndarray) -> int:
        pv_avail = float(obs[1]) * self.cfg.pv_ref_kw
        load = float(obs[2]) * self.cfg.load_ref_kw
        deficit = max(0.0, load - pv_avail)
        if deficit <= 0.0:
            return 0
        level_kw = self.rated_kw / (self.n_levels - 1)
        level = math.ceil(deficit / level_kw)
        return int(min(self.n_levels - 1, max(0, level)))


@dataclass
class BatteryFirstBaseline:
    """A smarter heuristic: lean on the battery, only run diesel when depleted.

    Provided as a second reference point -- it discharges the battery before
    committing diesel, and only commits the genset when SoC is low and there is
    a real deficit.
    """

    n_levels: int = 5
    rated_kw: float = 16.0
    soc_floor: float = 0.25
    cfg: EnvConfig = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.cfg is None:
            self.cfg = EnvConfig(n_diesel_levels=self.n_levels)

    def act(self, obs: np.ndarray) -> int:
        soc_norm = float(obs[0])
        pv_avail = float(obs[1]) * self.cfg.pv_ref_kw
        load = float(obs[2]) * self.cfg.load_ref_kw
        deficit = max(0.0, load - pv_avail)
        if deficit <= 0.0 or soc_norm > self.soc_floor:
            return 0
        level_kw = self.rated_kw / (self.n_levels - 1)
        level = math.ceil(deficit / level_kw)
        return int(min(self.n_levels - 1, max(0, level)))
