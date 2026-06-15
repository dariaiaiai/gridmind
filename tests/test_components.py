"""Tests for the physical component models."""

import numpy as np
import pytest

from gridmind.env.components import Battery, DieselGenerator, PVArray


# --- PV array -------------------------------------------------------------- #
def test_pv_current_monotonic_decreasing_in_voltage():
    pv = PVArray()
    currents = [pv.current(v, 1000.0) for v in range(0, 36, 2)]
    assert all(b <= a + 1e-9 for a, b in zip(currents, currents[1:]))


def test_pv_power_scales_with_irradiance():
    pv = PVArray()
    p_full = pv.available_power(1000.0)
    p_half = pv.available_power(500.0)
    assert p_full > p_half > 0.0
    assert pv.available_power(0.0) == 0.0


def test_pv_vectorised_series_matches_scalar():
    pv = PVArray()
    irr = np.array([0.0, 200.0, 600.0, 1000.0])
    series = pv.available_power_series(irr)
    scalar = np.array([pv.available_power(x) for x in irr])
    assert np.allclose(series, scalar, rtol=1e-3, atol=1.0)


# --- Battery --------------------------------------------------------------- #
def test_battery_charge_increases_soc_then_caps():
    b = Battery(capacity_kwh=10.0, soc=0.5, soc_max=0.9, max_c_rate=1.0)
    applied = b.step(5.0, dt_h=0.5)  # try to charge 5 kW for 30 min
    assert applied > 0.0
    assert 0.5 < b.soc <= 0.9


def test_battery_respects_soc_min_on_discharge():
    b = Battery(capacity_kwh=10.0, soc=0.16, soc_min=0.15, max_c_rate=1.0)
    bus = b.step(-5.0, dt_h=1.0)  # demand discharge
    assert bus <= 0.0  # delivers to bus (negative convention)
    assert b.soc >= 0.15 - 1e-9


def test_battery_round_trip_efficiency_loss():
    b = Battery(capacity_kwh=10.0, soc=0.5, charge_eff=0.9, discharge_eff=0.9,
                max_c_rate=1.0)
    e0 = b.energy_kwh()
    b.step(2.0, dt_h=1.0)     # charge 2 kWh from bus
    charged = b.energy_kwh() - e0
    assert charged == pytest.approx(2.0 * 0.9, rel=1e-6)  # 90% stored


# --- Diesel ---------------------------------------------------------------- #
def test_diesel_fuel_curve_affine_and_capped():
    g = DieselGenerator(rated_kw=16.0, a=0.08, b=0.25)
    assert g.fuel_lph(0.0) == 0.0
    # affine: idle term + marginal term
    assert g.fuel_lph(8.0) == pytest.approx(0.08 * 16 + 0.25 * 8)
    # capped at rated
    res = g.dispatch(100.0, dt_h=1.0)
    assert res.power_kw == pytest.approx(16.0)
    assert res.fuel_l == pytest.approx(0.08 * 16 + 0.25 * 16)


def test_diesel_off_consumes_no_fuel():
    g = DieselGenerator()
    res = g.dispatch(0.0, dt_h=1.0)
    assert res.power_kw == 0.0 and res.fuel_l == 0.0
