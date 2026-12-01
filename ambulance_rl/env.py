"""Gymnasium wrapper around the simulator (semi-MDP: steps are decision points).

Each step returns info["tau"], the minutes that passed until the next decision,
so agents can discount by gamma ** tau.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .config import CityConfig
from .metrics import summarize_day
from .simulator import Simulator, Status

N_STATUS = len(Status)
PER_AMBULANCE = 4 + N_STATUS + 1   # position (2), destination (2), status one-hot, time-to-free


class AmbulanceEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cfg: CityConfig):
        """cfg.station_features=False gives only the raw observation from the proposal."""
        super().__init__()
        self.cfg = cfg
        self.sim = Simulator(cfg)
        self.station_features = cfg.station_features
        n_a, n_z = cfg.n_ambulances, cfg.n_zones
        self.obs_dim = PER_AMBULANCE * n_a + 2 + n_z + n_a + (4 * cfg.n_stations if self.station_features else 0)
        self.observation_space = spaces.Box(-np.inf, np.inf, (self.obs_dim,), np.float32)
        self.action_space = spaces.Discrete(cfg.n_stations)
        self._n_seen = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        day_seed = seed if seed is not None else int(self.np_random.integers(2**31 - 1))
        self.sim.reset(day_seed)
        self.sim.run_until_decision()
        # Calls reached before the first decision are not credited to any action.
        self._n_seen = len(self.sim.reached)
        return self._obs(), {"day_seed": day_seed}

    def step(self, action):
        sim, cfg = self.sim, self.cfg
        t0 = sim.t
        coverage = 0.0
        if sim.pending is not None:      # None only on a day with no decisions at all
            sim.apply_action(int(action))
            coverage = sim.coverage()
        sim.run_until_decision()

        new = sim.reached[self._n_seen:]
        self._n_seen = len(sim.reached)
        rts = np.array([sim.calls[i].response_time for i in new])
        zones = np.array([sim.calls[i].zone for i in new], dtype=int)
        late = (rts > cfg.threshold).astype(float)
        # Per-call weight: 1 when fairness_weight = 0; zone_fair_weight when it is 1.
        fw = cfg.fairness_weight
        w = (1 - fw) + fw * cfg.zone_fair_weight[zones]
        time_cost = (w * rts).sum()
        late_w = w if cfg.fair_late_penalty else np.ones_like(w)
        late_cost = cfg.late_penalty * (late_w * late).sum()
        reward = -(time_cost + late_cost) + cfg.coverage_weight * coverage
        reward *= cfg.reward_scale

        terminated = sim.done
        info = {"tau": sim.t - t0, "response_times": rts, "coverage": coverage}
        if terminated:
            info["episode_metrics"] = summarize_day(sim)
        return self._obs(), float(reward), terminated, False, info

    def _obs(self) -> np.ndarray:
        sim, cfg = self.sim, self.cfg
        scale = max(cfg.grid_size - 1, 1)
        feats = []
        for amb in sim.ambulances:
            p = amb.position(sim.t)
            status = np.zeros(N_STATUS)
            status[amb.status] = 1.0
            feats += [p[0] / scale, p[1] / scale, amb.dest[0] / scale, amb.dest[1] / scale]
            feats += list(status)
            feats.append(sim.time_until_free(amb) / 60.0)
        angle = 2 * np.pi * (sim.t % 1440.0) / 1440.0
        feats += [np.sin(angle), np.cos(angle)]
        feats += list(sim.recent_call_counts() / 5.0)
        moving = np.zeros(cfg.n_ambulances)
        if sim.pending is not None:
            moving[sim.pending] = 1.0
        feats += list(moving)
        if self.station_features:
            feats += list(sim.station_features().reshape(-1))
        return np.asarray(feats, dtype=np.float32)
