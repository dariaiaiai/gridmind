"""Tests for the from-scratch PPO agent (Machine-Learning proof).

Includes a numerical gradient-check that validates the hand-derived
back-propagation against finite differences, and a regression test that the
shipped policy beats the diesel-priority baseline on held-out days.
"""

import os

import numpy as np
import pytest

from gridmind.control.baseline import DieselPriorityBaseline
from gridmind.control.ppo_agent import PPOAgent, PPOConfig, compute_gae
from gridmind.env.microgrid_env import MicrogridEnv
from gridmind.evaluate import evaluate

POLICY_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "ppo_policy.npz")


def _num_grad(loss_fn, params, key, eps=1e-6):
    g = np.zeros_like(params[key])
    flat, gf = params[key].ravel(), g.ravel()
    for i in range(flat.size):
        orig = flat[i]
        flat[i] = orig + eps
        lp = loss_fn()
        flat[i] = orig - eps
        lm = loss_fn()
        flat[i] = orig
        gf[i] = (lp - lm) / (2 * eps)
    return g


def test_policy_gradient_matches_numerical():
    rng = np.random.default_rng(0)
    agent = PPOAgent(6, 5, PPOConfig(seed=1, ent_coef=0.01))
    obs = rng.normal(size=(24, 6))
    actions = rng.integers(0, 5, size=24)
    old_logp = rng.normal(size=24) * 0.1
    adv = rng.normal(size=24)
    _, grads = agent.policy_loss_and_grad(obs, actions, old_logp, adv)
    for key in ("W1", "b1", "W2", "b2"):
        ng = _num_grad(
            lambda: agent.policy_loss_and_grad(obs, actions, old_logp, adv)[0],
            agent.policy.params, key,
        )
        rel = np.max(np.abs(ng - grads[key])) / (np.max(np.abs(ng)) + 1e-9)
        assert rel < 1e-4, f"policy grad mismatch in {key}: {rel}"


def test_value_gradient_matches_numerical():
    rng = np.random.default_rng(2)
    agent = PPOAgent(6, 5, PPOConfig(seed=3))
    obs = rng.normal(size=(24, 6))
    returns = rng.normal(size=24)
    _, grads = agent.value_loss_and_grad(obs, returns)
    for key in ("W1", "b1", "W2", "b2"):
        ng = _num_grad(
            lambda: agent.value_loss_and_grad(obs, returns)[0],
            agent.value.params, key,
        )
        rel = np.max(np.abs(ng - grads[key])) / (np.max(np.abs(ng)) + 1e-9)
        assert rel < 1e-4, f"value grad mismatch in {key}: {rel}"


def test_gae_matches_hand_computation():
    rewards = np.array([1.0, 1.0, 1.0])
    values = np.array([0.5, 0.5, 0.5])
    dones = np.array([False, False, True])
    gamma, lam = 0.99, 0.95
    adv, returns = compute_gae(rewards, values, dones, gamma, lam)
    # hand-rolled reference
    d2 = 1.0 - 0.5
    d1 = 1.0 + gamma * 0.5 - 0.5
    d0 = 1.0 + gamma * 0.5 - 0.5
    a2 = d2
    a1 = d1 + gamma * lam * a2
    a0 = d0 + gamma * lam * a1
    assert adv == pytest.approx([a0, a1, a2])
    assert returns == pytest.approx([a0 + 0.5, a1 + 0.5, a2 + 0.5])


def test_save_load_round_trip(tmp_path):
    agent = PPOAgent(6, 5, PPOConfig(seed=5))
    p = tmp_path / "p.npz"
    agent.save(str(p))
    loaded = PPOAgent.load(str(p))
    for key in ("W1", "b1", "W2", "b2"):
        assert np.allclose(agent.policy.params[key], loaded.policy.params[key])
        assert np.allclose(agent.value.params[key], loaded.value.params[key])
    obs = np.zeros(6)
    assert agent.act(obs) == loaded.act(obs)


@pytest.mark.skipif(not os.path.exists(POLICY_PATH), reason="shipped policy not built")
def test_shipped_policy_beats_baseline():
    env = MicrogridEnv(seed=0)
    seeds = list(range(50, 58))  # held-out days (training used incrementing seeds)
    agent = PPOAgent.load(POLICY_PATH)
    rl = evaluate(env, agent, seeds)
    bl = evaluate(env, DieselPriorityBaseline(), seeds)
    # The learned controller must cut diesel fuel substantially and not strand load.
    assert rl["diesel_fuel_l"] < 0.75 * bl["diesel_fuel_l"]
    assert rl["renewable_fraction"] > bl["renewable_fraction"]
    assert rl["unmet_load_kwh"] <= bl["unmet_load_kwh"] + 1e-6
