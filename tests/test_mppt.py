"""Tests for the perturb-&-observe MPPT (Electrical Engineering proof)."""

import math

import pytest

from gridmind.env.components import PVArray
from gridmind.power.mppt import MPPTController, perturb_and_observe, track_mpp


def test_po_climbs_left_flank():
    # Power rose while voltage rose -> keep increasing voltage.
    v_next = perturb_and_observe(v=20.0, i=8.0, v_prev=19.5, p_prev=20.0 * 7.9, step=0.5)
    assert v_next == pytest.approx(20.5)


def test_po_reverses_on_power_drop():
    # Voltage rose but power fell -> reverse direction (decrease voltage).
    v_next = perturb_and_observe(v=40.0, i=2.0, v_prev=39.5, p_prev=40.0 * 2.2, step=0.5)
    assert v_next == pytest.approx(39.5)


def test_po_no_change_when_power_flat():
    assert perturb_and_observe(30.0, 8.0, 29.5, 30.0 * 8.0, step=0.5) == 30.0


def test_tracks_true_mpp_across_irradiance():
    pv = PVArray()
    for irr in (1000.0, 700.0, 400.0):
        truth = pv.mpp(irr)
        v_mpp, p_mpp, _ = track_mpp(
            lambda v, irr=irr: pv.current(v, irr), v0=15.0, step=0.25, n_steps=400,
            v_bounds=(0.0, pv.voc),
        )
        # P&O should settle within a couple of perturbation steps of the true MPP.
        assert v_mpp == pytest.approx(truth.v, abs=1.0)
        assert p_mpp == pytest.approx(truth.p, rel=0.02)


def test_controller_clamps_voltage():
    ctrl = MPPTController(step=5.0, v_min=0.0, v_max=40.0, v=38.0)
    ctrl.reset(38.0)
    for _ in range(20):
        v = ctrl.update(current=10.0)  # always "more power" -> pushes up
        assert 0.0 <= v <= 40.0


def test_mpp_power_is_a_real_maximum():
    pv = PVArray()
    mpp = pv.mpp(1000.0)
    # Power at the MPP exceeds power at points either side of it.
    assert pv.power(mpp.v - 3.0, 1000.0) < mpp.p
    assert pv.power(mpp.v + 3.0, 1000.0) < mpp.p
    assert math.isfinite(mpp.p) and mpp.p > 0.0
