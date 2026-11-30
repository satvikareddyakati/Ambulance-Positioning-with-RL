"""Run a policy over a fixed set of simulated days."""
from __future__ import annotations

from .env import AmbulanceEnv
from .metrics import aggregate_days

# Test days are seeds 0..99. Training days use seeds from TRAIN_SEED_BASE upward,
# so no method ever trains on a test day.
TEST_SEEDS = list(range(100))
TRAIN_SEED_BASE = 1_000_000


def run_day(env: AmbulanceEnv, policy, seed: int) -> dict:
    obs, _ = env.reset(seed=seed)
    total, terminated, info = 0.0, False, {}
    while not terminated:
        action = policy(obs, env.sim) if env.sim.pending is not None else 0
        obs, reward, terminated, _, info = env.step(action)
        total += reward
    metrics = info["episode_metrics"]
    metrics["return"] = total
    return metrics


def evaluate(cfg, policy, seeds=TEST_SEEDS) -> dict:
    env = AmbulanceEnv(cfg)
    days = [run_day(env, policy, s) for s in seeds]
    return aggregate_days(days, cfg.n_zones, cfg.threshold)


def format_row(name: str, m: dict) -> str:
    return (f"{name:<16} {m['mean']:6.2f} ± {m['day_mean_ci95']:4.2f}   "
            f"{m['p90']:6.2f}   {m['pct_within']:6.1f}%   {m['n_calls']:6d}")


HEADER = (f"{'policy':<16} {'mean (min)':>13}   {'p90':>6}   {'≤ 8 min':>7}   {'calls':>6}\n"
          + "-" * 60)
