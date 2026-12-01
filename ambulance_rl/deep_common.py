"""Pieces shared by DQN and PPO: networks, seeding, day bookkeeping, evaluation."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .env import AmbulanceEnv
from .evaluate import TRAIN_SEED_BASE, evaluate

VALIDATION_SEEDS = list(range(500_000, 500_010))   # for learning curves only, never for testing


def mlp(n_in: int, n_out: int, hidden: int = 128, layers: int = 2) -> nn.Sequential:
    mods, d = [], n_in
    for _ in range(layers):
        mods += [nn.Linear(d, hidden), nn.ReLU()]
        d = hidden
    mods.append(nn.Linear(d, n_out))
    return nn.Sequential(*mods)


def set_seed(seed: int) -> np.random.Generator:
    torch.manual_seed(seed)
    torch.set_num_threads(1)   # small networks are faster single-threaded
    return np.random.default_rng(seed)


class DayStream:
    """Hands out training days (never test or validation days) and skips empty days."""

    def __init__(self, env: AmbulanceEnv, seed: int):
        self.env, self.seed, self.day = env, seed, 0

    def reset(self) -> np.ndarray:
        while True:
            obs, _ = self.env.reset(seed=TRAIN_SEED_BASE + self.seed * 100_000 + self.day)
            self.day += 1
            if self.env.sim.pending is not None:
                return obs


def greedy_policy(net: nn.Module, logits_fn=None):
    """Wrap a network as policy(obs, sim) -> station, picking the highest output."""
    @torch.no_grad()
    def policy(obs, sim):
        out = net(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
        if logits_fn is not None:
            out = logits_fn(out)
        mask = torch.as_tensor(sim.action_mask()).unsqueeze(0)
        return int(out.masked_fill(~mask, -torch.inf).argmax(dim=1).item())
    return policy


def validation_score(cfg, policy) -> float:
    return evaluate(cfg, policy, seeds=VALIDATION_SEEDS)["mean"]
