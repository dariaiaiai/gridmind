"""Compact from-scratch PPO agent (NumPy only).

Machine-Learning proof: a self-contained Proximal Policy Optimization
implementation -- two-layer tanh MLP policy and value networks, Generalized
Advantage Estimation, the clipped surrogate objective, an entropy bonus and a
hand-written Adam optimizer.  No deep-learning framework is used; the
back-propagation is derived analytically and verified by a numerical
gradient-check in the test-suite (``tests/test_ppo.py``).

The agent learns a supervisory dispatch policy for :class:`MicrogridEnv` that
reduces diesel fuel use and CO2 versus the rule-based baseline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


# --------------------------------------------------------------------------- #
# Small numeric helpers
# --------------------------------------------------------------------------- #
def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    ez = np.exp(z)
    return ez / ez.sum(axis=-1, keepdims=True)


# --------------------------------------------------------------------------- #
# Two-layer tanh MLP with analytic backward pass
# --------------------------------------------------------------------------- #
class MLP:
    """y = W2 @ tanh(W1 @ x + b1) + b2 with an explicit backward pass."""

    def __init__(self, in_dim: int, hidden: int, out_dim: int, rng: np.random.Generator,
                 out_scale: float = 1.0) -> None:
        self.params: Dict[str, np.ndarray] = {
            "W1": rng.normal(0, 1.0 / np.sqrt(in_dim), (hidden, in_dim)),
            "b1": np.zeros(hidden),
            "W2": rng.normal(0, out_scale / np.sqrt(hidden), (out_dim, hidden)),
            "b2": np.zeros(out_dim),
        }

    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, tuple]:
        z1 = x @ self.params["W1"].T + self.params["b1"]
        h = np.tanh(z1)
        z2 = h @ self.params["W2"].T + self.params["b2"]
        return z2, (x, h)

    def backward(self, dz2: np.ndarray, cache: tuple) -> Dict[str, np.ndarray]:
        x, h = cache
        grads = {
            "W2": dz2.T @ h,
            "b2": dz2.sum(axis=0),
        }
        dh = dz2 @ self.params["W2"]
        dz1 = dh * (1.0 - h * h)  # tanh'
        grads["W1"] = dz1.T @ x
        grads["b1"] = dz1.sum(axis=0)
        return grads


class Adam:
    """Adam optimizer over a parameter dict."""

    def __init__(self, params: Dict[str, np.ndarray], lr: float = 3e-3,
                 betas: Tuple[float, float] = (0.9, 0.999), eps: float = 1e-8) -> None:
        self.params = params
        self.lr, self.b1, self.b2, self.eps = lr, betas[0], betas[1], eps
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, grads: Dict[str, np.ndarray], max_grad_norm: Optional[float] = None) -> None:
        if max_grad_norm is not None:
            total = np.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
            if total > max_grad_norm and total > 0:
                scale = max_grad_norm / total
                grads = {k: g * scale for k, g in grads.items()}
        self.t += 1
        for k, g in grads.items():
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            mhat = self.m[k] / (1 - self.b1 ** self.t)
            vhat = self.v[k] / (1 - self.b2 ** self.t)
            self.params[k] -= self.lr * mhat / (np.sqrt(vhat) + self.eps)


# --------------------------------------------------------------------------- #
# Advantage estimation
# --------------------------------------------------------------------------- #
def compute_gae(rewards: np.ndarray, values: np.ndarray, dones: np.ndarray,
                gamma: float, lam: float) -> Tuple[np.ndarray, np.ndarray]:
    """Generalized Advantage Estimation over a flat trajectory.

    ``dones[t]`` is True if step ``t`` is the last of its (terminal) episode, in
    which case bootstrapping stops (next value = 0).
    """
    n = len(rewards)
    adv = np.zeros(n, dtype=float)
    last = 0.0
    for t in reversed(range(n)):
        next_v = 0.0 if dones[t] else values[t + 1] if t + 1 < n else 0.0
        nonterminal = 0.0 if dones[t] else 1.0
        delta = rewards[t] + gamma * next_v - values[t]
        last = delta + gamma * lam * nonterminal * last
        adv[t] = last
    returns = adv + values
    return adv, returns


# --------------------------------------------------------------------------- #
# PPO agent
# --------------------------------------------------------------------------- #
@dataclass
class PPOConfig:
    hidden: int = 64
    gamma: float = 0.99
    lam: float = 0.95
    clip_eps: float = 0.2
    lr: float = 3e-3
    epochs: int = 10
    minibatch: int = 256
    episodes_per_iter: int = 8
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5
    seed: int = 0


class PPOAgent:
    """Proximal Policy Optimization for a discrete-action environment."""

    def __init__(self, obs_dim: int, n_actions: int, cfg: Optional[PPOConfig] = None) -> None:
        self.cfg = cfg or PPOConfig()
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        rng = np.random.default_rng(self.cfg.seed)
        self.rng = rng
        self.policy = MLP(obs_dim, self.cfg.hidden, n_actions, rng, out_scale=0.01)
        self.value = MLP(obs_dim, self.cfg.hidden, 1, rng, out_scale=1.0)
        self.opt_p = Adam(self.policy.params, lr=self.cfg.lr)
        self.opt_v = Adam(self.value.params, lr=self.cfg.lr)

    # -- inference ---------------------------------------------------------- #
    def policy_dist(self, obs: np.ndarray) -> np.ndarray:
        logits, _ = self.policy.forward(np.atleast_2d(obs))
        return softmax(logits)

    def act(self, obs: np.ndarray, deterministic: bool = True) -> int:
        pi = self.policy_dist(obs)[0]
        if deterministic:
            return int(np.argmax(pi))
        return int(self.rng.choice(self.n_actions, p=pi))

    def value_of(self, obs: np.ndarray) -> float:
        v, _ = self.value.forward(np.atleast_2d(obs))
        return float(v[0, 0])

    # -- losses (also used by the gradient-check test) ---------------------- #
    def policy_loss_and_grad(self, obs, actions, old_logp, adv):
        """Clipped PPO surrogate + entropy bonus; returns (loss, param-grads)."""
        n = len(actions)
        logits, cache = self.policy.forward(obs)
        pi = softmax(logits)
        logpi = np.log(pi + 1e-12)
        logp = logpi[np.arange(n), actions]
        ratio = np.exp(logp - old_logp)
        surr1 = ratio * adv
        clipped = np.clip(ratio, 1 - self.cfg.clip_eps, 1 + self.cfg.clip_eps)
        surr2 = clipped * adv
        entropy = -(pi * logpi).sum(axis=1)
        loss = -np.mean(np.minimum(surr1, surr2)) - self.cfg.ent_coef * np.mean(entropy)

        # dL/dlogp via the min() branch selection (matches autodiff).
        take1 = surr1 <= surr2
        inbounds = (ratio > 1 - self.cfg.clip_eps) & (ratio < 1 + self.cfg.clip_eps)
        dmin_dlogp = np.where(take1, ratio * adv, adv * ratio * inbounds)
        dL_dlogp = -dmin_dlogp / n  # (n,)

        onehot = np.zeros_like(pi)
        onehot[np.arange(n), actions] = 1.0
        dz_pg = dL_dlogp[:, None] * (onehot - pi)
        # entropy gradient wrt logits: dH/dz = -pi*(logpi + H)
        H = entropy[:, None]
        dz_ent = self.cfg.ent_coef / n * pi * (logpi + H)
        dz = dz_pg + dz_ent
        grads = self.policy.backward(dz, cache)
        return loss, grads

    def value_loss_and_grad(self, obs, returns):
        """0.5 * MSE(value, returns); returns (loss, param-grads)."""
        n = len(returns)
        v, cache = self.value.forward(obs)
        v = v[:, 0]
        diff = v - returns
        loss = 0.5 * np.mean(diff * diff)
        dv = (diff / n)[:, None]
        grads = self.value.backward(dv, cache)
        return loss, grads

    # -- training ----------------------------------------------------------- #
    def _collect(self, env) -> Dict[str, np.ndarray]:
        obs_buf, act_buf, logp_buf, val_buf, rew_buf, done_buf = [], [], [], [], [], []
        for _ in range(self.cfg.episodes_per_iter):
            obs, _ = env.reset()
            done = False
            while not done:
                pi = self.policy_dist(obs)[0]
                a = int(self.rng.choice(self.n_actions, p=pi))
                logp = float(np.log(pi[a] + 1e-12))
                v = self.value_of(obs)
                next_obs, r, term, trunc, _ = env.step(a)
                done = term or trunc
                obs_buf.append(obs)
                act_buf.append(a)
                logp_buf.append(logp)
                val_buf.append(v)
                rew_buf.append(r)
                done_buf.append(done)
                obs = next_obs
        return {
            "obs": np.array(obs_buf, dtype=float),
            "actions": np.array(act_buf, dtype=int),
            "old_logp": np.array(logp_buf, dtype=float),
            "values": np.array(val_buf, dtype=float),
            "rewards": np.array(rew_buf, dtype=float),
            "dones": np.array(done_buf, dtype=bool),
        }

    def train(self, env, n_iters: int = 200, log_every: int = 20,
              logger=None) -> List[float]:
        """Train on ``env`` for ``n_iters`` PPO iterations; return return-history."""
        history: List[float] = []
        for it in range(n_iters):
            batch = self._collect(env)
            adv, returns = compute_gae(
                batch["rewards"], batch["values"], batch["dones"],
                self.cfg.gamma, self.cfg.lam,
            )
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            obs, actions = batch["obs"], batch["actions"]
            old_logp = batch["old_logp"]
            ep_return = batch["rewards"].sum() / self.cfg.episodes_per_iter
            history.append(ep_return)

            n = len(actions)
            idx = np.arange(n)
            for _ in range(self.cfg.epochs):
                self.rng.shuffle(idx)
                for start in range(0, n, self.cfg.minibatch):
                    mb = idx[start:start + self.cfg.minibatch]
                    _, pg = self.policy_loss_and_grad(
                        obs[mb], actions[mb], old_logp[mb], adv[mb])
                    self.opt_p.step(pg, self.cfg.max_grad_norm)
                    _, vg = self.value_loss_and_grad(obs[mb], returns[mb])
                    self.opt_v.step(vg, self.cfg.max_grad_norm)

            if logger and (it % log_every == 0 or it == n_iters - 1):
                logger(it, ep_return)
        return history

    # -- persistence -------------------------------------------------------- #
    def save(self, path: str) -> None:
        np.savez(
            path,
            obs_dim=self.obs_dim,
            n_actions=self.n_actions,
            hidden=self.cfg.hidden,
            **{f"p_{k}": v for k, v in self.policy.params.items()},
            **{f"v_{k}": v for k, v in self.value.params.items()},
        )

    @classmethod
    def load(cls, path: str) -> "PPOAgent":
        data = np.load(path)
        cfg = PPOConfig(hidden=int(data["hidden"]))
        agent = cls(int(data["obs_dim"]), int(data["n_actions"]), cfg)
        for k in ("W1", "b1", "W2", "b2"):
            agent.policy.params[k] = data[f"p_{k}"]
            agent.value.params[k] = data[f"v_{k}"]
        return agent
