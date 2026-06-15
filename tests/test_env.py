"""Tests for the gymnasium microgrid environment (Systems Engineering proof)."""

import pytest

from gridmind.env.microgrid_env import MicrogridEnv
from gridmind.env.profiles import ProfileConfig


def test_reset_obs_in_space():
    env = MicrogridEnv(seed=0)
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    assert isinstance(info, dict)


def test_episode_length_matches_profile():
    cfg = ProfileConfig(steps_per_day=96)
    env = MicrogridEnv(profile_cfg=cfg, seed=1)
    env.reset(seed=1)
    steps = 0
    done = False
    while not done:
        _, _, term, trunc, _ = env.step(0)
        done = term or trunc
        steps += 1
    assert steps == 96


def test_power_balance_and_no_unmet_with_full_diesel():
    # With diesel always at max, the genset alone (16 kW) covers the load,
    # so there must be zero unmet load and the ledger must balance.
    env = MicrogridEnv(seed=2)
    env.reset(seed=2)
    done = False
    while not done:
        _, _, term, trunc, info = env.step(env.action_space.n - 1)
        done = term or trunc
    led = env.ledger
    assert led.unmet_load_kwh == 0.0
    # served + unmet == demand (energy conservation at the load bus)
    assert led.served_load_kwh + led.unmet_load_kwh == \
        pytest.approx(led.load_demand_kwh, rel=1e-9)


def test_determinism_same_seed():
    env = MicrogridEnv(seed=0)
    r1 = _run(env, seed=7)
    r2 = _run(env, seed=7)
    assert r1 == r2


def test_soc_stays_within_bounds():
    env = MicrogridEnv(seed=3)
    obs, _ = env.reset(seed=3)
    done = False
    while not done:
        a = env.action_space.sample()
        _, _, term, trunc, info = env.step(a)
        assert env.battery.soc_min - 1e-6 <= info["soc"] <= env.battery.soc_max + 1e-6
        done = term or trunc


def _run(env, seed):
    env.reset(seed=seed)
    total = 0.0
    done = False
    while not done:
        _, r, term, trunc, _ = env.step(1)
        total += r
        done = term or trunc
    return round(total, 6)
