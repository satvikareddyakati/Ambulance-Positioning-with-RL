"""Evaluate the three fixed-rule baselines on the 100 test days.

Usage: python scripts/run_baselines.py --config tiny
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ambulance_rl.config import CONFIGS
from ambulance_rl.baselines import BASELINES
from ambulance_rl.evaluate import evaluate, format_row, HEADER


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", choices=CONFIGS, default="tiny")
    p.add_argument("--coverage-weight", type=float, default=0.0)
    args = p.parse_args()
    cfg = CONFIGS[args.config](coverage_weight=args.coverage_weight)

    print(f"City '{cfg.name}': {cfg.grid_size}x{cfg.grid_size}, {cfg.n_stations} stations, "
          f"{cfg.n_ambulances} ambulances, {cfg.hourly_rates.sum():.1f} expected calls/day\n")
    print(HEADER)
    for name, policy in BASELINES.items():
        m = evaluate(cfg, policy)
        print(format_row(name, m))
        zones = " ".join(f"{z:5.1f}" for z in m["zone_mean"])
        print(f"{'':<16} per-zone mean: {zones}")


if __name__ == "__main__":
    main()
