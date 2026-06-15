"""Tests for the environmental metrics (Environmental Engineering proof)."""

import pytest

from gridmind.metrics import (
    CO2_KG_PER_LITRE_DIESEL,
    EnergyLedger,
    co2_from_diesel,
    compare,
    fuel_saved,
    renewable_fraction,
)


def test_co2_factor_linear():
    assert co2_from_diesel(0.0) == 0.0
    assert co2_from_diesel(10.0) == pytest.approx(10.0 * CO2_KG_PER_LITRE_DIESEL)
    assert co2_from_diesel(-5.0) == 0.0  # clamped


def test_renewable_fraction_clamped():
    assert renewable_fraction(0.0, 0.0) == 0.0
    assert renewable_fraction(50.0, 100.0) == pytest.approx(0.5)
    assert renewable_fraction(200.0, 100.0) == 1.0  # cannot exceed 1


def test_ledger_accumulates_and_derives():
    led = EnergyLedger()
    # one hour: PV serves 4 kW load directly, diesel serves 2 kW, no battery
    led.add_step(
        1.0, pv_to_load=4.0, pv_to_batt=0.0, pv_curtailed=0.0, batt_to_load=0.0,
        diesel_to_load=2.0, diesel_to_batt=0.0, unmet=0.0, demand=6.0, fuel_l=1.5,
    )
    # one hour: battery (PV-charged) serves all 6 kW, diesel off
    led.add_step(
        1.0, pv_to_load=0.0, pv_to_batt=0.0, pv_curtailed=0.0, batt_to_load=6.0,
        diesel_to_load=0.0, diesel_to_batt=0.0, unmet=0.0, demand=6.0, fuel_l=0.0,
    )
    assert led.served_load_kwh == pytest.approx(12.0)
    assert led.diesel_fuel_l == pytest.approx(1.5)
    assert led.co2_kg == pytest.approx(1.5 * CO2_KG_PER_LITRE_DIESEL)
    # renewable served = pv_to_load(4) + batt_to_load(6) of 12 -> 10/12
    assert led.renewable_fraction == pytest.approx(10.0 / 12.0, rel=1e-6)
    assert led.diesel_runtime_h == pytest.approx(1.0)


def test_unmet_fraction_and_compare():
    led = EnergyLedger()
    led.add_step(1.0, pv_to_load=0.0, pv_to_batt=0.0, pv_curtailed=0.0,
                 batt_to_load=0.0, diesel_to_load=8.0, diesel_to_batt=0.0,
                 unmet=2.0, demand=10.0, fuel_l=3.0)
    assert led.unmet_fraction == pytest.approx(0.2)

    baseline = {"diesel_fuel_l": 50.0, "renewable_fraction": 0.30}
    controller = {"diesel_fuel_l": 20.0, "renewable_fraction": 0.60}
    cmp = compare(baseline, controller)
    assert cmp["fuel_saved_l"] == pytest.approx(30.0)
    assert cmp["fuel_saved_pct"] == pytest.approx(60.0)
    assert fuel_saved(50.0, 20.0) == pytest.approx(30.0)
    assert cmp["renewable_fraction_gain"] == pytest.approx(0.30)
