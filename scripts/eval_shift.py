"""Stretch goal 4: test trained policies and baselines on unusual days.

Nobody is told about the change: call generation uses the shifted rates, but every
policy (and the station features) still sees the planned rates. Only the recent-call
counts in the observation can reveal it.

Scenarios on the main city (both use the zone with the lowest planned demand, i.e. the
place where an unexpected event is least covered):
  double_all_day : that zone gets 2x its calls all day (as in the proposal)
  evening_event  : that zone gets 5x its calls from 18:00 to 23:00 (a concert/game)

Usage: python scripts/eval_shift.py          (after run_all.sh)
Writes results/shift.md.
"""
import glob
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json

import numpy as np

from ambulance_rl.baselines import BASELINES
from ambulance_rl.config import main_config
from ambulance_rl.evaluate import evaluate
from ambulance_rl.loading import load_policy

QUIET_ZONE = int(np.argmin(main_config().hourly_rates.sum(axis=1)))
SCENARIOS = {
    "normal": None,
    "double_all_day": (QUIET_ZONE, 0, 24, 2.0),
    "evening_event": (QUIET_ZONE, 18, 23, 5.0),
}


def main():
    rows = defaultdict(dict)        # method -> scenario -> (mean, mean zone time, n seeds)
    for sc, shift in SCENARIOS.items():
        cfg = main_config(shift=shift)
        for name, pol in BASELINES.items():
            m = evaluate(cfg, pol)
            rows[name][sc] = (m["mean"], m["zone_mean"][QUIET_ZONE], 0)
        groups = defaultdict(list)
        for path in sorted(glob.glob("results/runs/main_*.json")):
            with open(path) as f:
                a = json.load(f)["args"]
            groups[f"{a['algo']}_{a['tag']}"].append(path)
        for key, paths in groups.items():
            means, zone = [], []
            for p in paths:
                cfg_p, pol = load_policy(p, shift=shift)
                m = evaluate(cfg_p, pol)
                means.append(m["mean"])
                zone.append(m["zone_mean"][QUIET_ZONE])
            rows[key][sc] = (float(np.mean(means)), float(np.mean(zone)), len(paths))
        print(f"done: {sc}", flush=True)

    lines = ["# Shifted conditions (main city, 100 test days)", "",
             f"Shifted zone: {QUIET_ZONE} (lowest planned demand). Each cell: city-wide mean "
             f"response time / mean response time in the shifted zone (minutes). Learned "
             "methods are averaged over seeds.", "",
             "| Method | " + " | ".join(SCENARIOS) + " | Seeds |",
             "|---|" + "---|" * (len(SCENARIOS) + 1)]
    for name, d in rows.items():
        cells = [f"{d[s][0]:.2f} / {d[s][1]:.2f}" if s in d else "—" for s in SCENARIOS]
        n = next(iter(d.values()))[2]
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {n or '—'} |")
    os.makedirs("results", exist_ok=True)
    with open("results/shift.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
