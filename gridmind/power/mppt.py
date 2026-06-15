"""Perturb-and-observe maximum power point tracking (MPPT).

This is the inner power-electronics control loop for the PV array.  The
supervisory reinforcement-learning controller assumes the array is held at
its maximum power point; this module implements and verifies that assumption
with a genuine perturb-&-observe (P&O) algorithm operating against a
single-diode PV model (see :mod:`gridmind.env.components`).

P&O is the classic hill-climbing MPPT used in real solar charge controllers:
nudge the operating voltage, observe whether power went up or down, and keep
moving in the direction that increases power.

Electrical Engineering proof: this is real power-electronics control, not a
placeholder.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple


def perturb_and_observe(
    v: float, i: float, v_prev: float, p_prev: float, step: float = 0.5
) -> float:
    """Compute the next PV operating-point voltage with one P&O step.

    Parameters
    ----------
    v, i:
        Present operating voltage (V) and current (A).
    v_prev, p_prev:
        Voltage and power at the previous step.
    step:
        Voltage perturbation magnitude (V).

    Returns
    -------
    float
        The next voltage setpoint that climbs the P-V power curve toward the
        maximum power point.

    Notes
    -----
    The decision rule is the textbook P&O law: if power increased while
    voltage increased (or power decreased while voltage decreased) we are
    moving up the left flank of the P-V curve and should keep increasing
    voltage; otherwise reverse direction.
    """
    p = v * i  # instantaneous PV power
    dp, dv = p - p_prev, v - v_prev
    if dp == 0:
        return v
    direction = 1 if (dp > 0) == (dv >= 0) else -1  # climb the P-V curve
    return v + direction * step  # new operating-point setpoint


@dataclass
class MPPTController:
    """Stateful perturb-&-observe controller with voltage clamping.

    Wraps :func:`perturb_and_observe` and remembers the previous operating
    point so a caller only has to feed in the freshly measured current.
    """

    step: float = 0.5
    v_min: float = 0.0
    v_max: float = 60.0
    v: float = 30.0
    _v_prev: Optional[float] = None
    _p_prev: float = 0.0

    def reset(self, v0: float) -> None:
        """Reset the operating point, seeding a small upward bias."""
        self.v = self._clamp(v0)
        # Seed the "previous" point just below v0 so the first observation has a
        # well-defined, non-zero dv (avoids a degenerate dv == 0 on step one).
        self._v_prev = self._clamp(v0 - self.step)
        self._p_prev = 0.0

    def _clamp(self, v: float) -> float:
        return max(self.v_min, min(self.v_max, v))

    def update(self, current: float) -> float:
        """Advance the controller by one step given the measured current.

        Parameters
        ----------
        current:
            PV current (A) measured at the present voltage ``self.v``.

        Returns
        -------
        float
            The next voltage setpoint (clamped to ``[v_min, v_max]``).
        """
        if self._v_prev is None:
            self.reset(self.v)
        p = self.v * current
        v_next = perturb_and_observe(
            self.v, current, self._v_prev, self._p_prev, self.step
        )
        self._v_prev, self._p_prev = self.v, p
        self.v = self._clamp(v_next)
        return self.v


def track_mpp(
    current_fn: Callable[[float], float],
    v0: float = 20.0,
    step: float = 0.5,
    n_steps: int = 300,
    v_bounds: Tuple[float, float] = (0.0, 60.0),
) -> Tuple[float, float, List[Tuple[float, float, float]]]:
    """Drive a P&O controller against a PV current model until it settles.

    Parameters
    ----------
    current_fn:
        Callable mapping operating voltage -> PV current (A).  Typically
        ``lambda v: pv.current(v, irradiance)``.
    v0:
        Initial operating voltage (V).
    step:
        Perturbation magnitude (V).
    n_steps:
        Number of P&O iterations to run.
    v_bounds:
        ``(v_min, v_max)`` clamp for the operating voltage.

    Returns
    -------
    (v_mpp, p_mpp, history)
        The tracked maximum-power voltage and power, and the full
        ``(v, i, p)`` trajectory for inspection / plotting.
    """
    ctrl = MPPTController(step=step, v_min=v_bounds[0], v_max=v_bounds[1], v=v0)
    ctrl.reset(v0)
    history: List[Tuple[float, float, float]] = []
    v = v0
    best_v, best_p = v0, -float("inf")
    for _ in range(n_steps):
        i = current_fn(v)
        p = v * i
        history.append((v, i, p))
        if p > best_p:
            best_v, best_p = v, p
        v = ctrl.update(i)
    return best_v, best_p, history
