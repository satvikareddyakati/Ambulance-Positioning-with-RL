"""Tabular SMDP Q-learning for the tiny city.

Update (Bradtke & Duff, 1995; Sutton, Precup & Singh, 1999):
    Q(s,a) <- Q(s,a) + alpha * [ r + gamma**tau * max_a' Q(s',a') - Q(s,a) ]
where tau is the minutes between the two decisions. Rewards earned inside the
interval are not discounted individually; with short intervals this is a small
approximation, worth mentioning in the report.

Discrete state (deliberately small):
    - the station nearest to the ambulance being positioned
    - time-of-day bin (only 1 bin by default; the tiny city's rates are constant)
    - for every other ambulance: the station it is at / heading to, or "busy"
"""
from __future__ import annotations

import json

import numpy as np

from .env import AmbulanceEnv
from .evaluate import TRAIN_SEED_BASE


class TabularQAgent:
    def __init__(self, cfg, alpha=None, alpha_power=0.7, gamma=0.995, n_time_bins=1, seed=0):
        """alpha=None uses a per-(s,a) step size 1 / (1 + visits) ** alpha_power, which
        averages away the very noisy rewards (Even-Dar & Mansour, 2003). Pass a number
        for a constant step size instead."""
        self.cfg = cfg
        self.alpha = alpha
        self.alpha_power = alpha_power
        self.gamma = gamma            # per minute: 0.995**60 ~ 0.74 per hour
        self.n_time_bins = n_time_bins
        self.rng = np.random.default_rng(seed)
        self.q: dict[tuple, np.ndarray] = {}
        self.visits: dict[tuple, np.ndarray] = {}

    def state(self, sim) -> tuple:
        cfg = self.cfg
        amb = sim.ambulances[sim.pending]
        pos = np.asarray(amb.position(sim.t))
        here = int(np.argmin(np.abs(cfg.station_xy - pos).sum(axis=1)))
        time_bin = int((sim.t % 1440.0) / 1440.0 * self.n_time_bins)
        busy = cfg.n_stations
        others = tuple(o.station if (o.available and o.station is not None) else busy
                       for o in sim.ambulances if o.id != amb.id)
        return (here, time_bin) + others

    def _row(self, s):
        if s not in self.q:
            self.q[s] = np.zeros(self.cfg.n_stations)
            self.visits[s] = np.zeros(self.cfg.n_stations, dtype=int)
        return self.q[s]

    def act(self, s, eps: float) -> int:
        row = self._row(s)
        if self.rng.random() < eps:
            return int(self.rng.integers(len(row)))
        best = np.flatnonzero(row == row.max())
        return int(self.rng.choice(best))

    def greedy_policy(self, obs, sim) -> int:
        """For evaluation. Unseen states fall back to station 0 (counted in `unseen`)."""
        s = self.state(sim)
        if s not in self.q:
            self.unseen = getattr(self, "unseen", 0) + 1
            return 0
        return int(np.argmax(self.q[s]))

    def update(self, s, a, r, tau, s_next, terminal):
        row = self._row(s)
        target = r if terminal else r + self.gamma ** tau * self._row(s_next).max()
        self.visits[s][a] += 1
        alpha = self.alpha if self.alpha is not None else 1.0 / self.visits[s][a] ** self.alpha_power
        row[a] += alpha * (target - row[a])

    def save(self, path):
        data = {"q": {json.dumps(list(k)): v.tolist() for k, v in self.q.items()},
                "visits": {json.dumps(list(k)): v.tolist() for k, v in self.visits.items()}}
        with open(path, "w") as f:
            json.dump(data, f)


def train(cfg, episodes=3000, seed=0, eps_start=1.0, eps_end=0.05, decay_frac=0.6,
          **agent_kw):
    """Train on fresh random days. Returns the agent and per-episode mean response time."""
    env = AmbulanceEnv(cfg)
    agent = TabularQAgent(cfg, seed=seed, **agent_kw)
    curve = []
    decay_eps = max(1, int(decay_frac * episodes))
    for ep in range(episodes):
        eps = max(eps_end, eps_start - (eps_start - eps_end) * ep / decay_eps)
        env.reset(seed=TRAIN_SEED_BASE + seed * 100_000 + ep)
        terminated, info = env.sim.done and env.sim.pending is None, {}
        while not terminated:
            if env.sim.pending is None:          # day with no decision points
                _, _, terminated, _, info = env.step(0)
                break
            s = agent.state(env.sim)
            a = agent.act(s, eps)
            _, r, terminated, _, info = env.step(a)
            s_next = None if terminated else agent.state(env.sim)
            agent.update(s, a, r, info["tau"], s_next, terminated)
        if "episode_metrics" in info:
            curve.append(info["episode_metrics"]["mean"])
    return agent, np.array(curve)
