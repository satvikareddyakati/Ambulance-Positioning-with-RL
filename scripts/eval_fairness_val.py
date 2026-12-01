"""Compare plain PPO and fairness-weight candidates on validation days (500,000–500,009).

All three settings are run through the same evaluation so mean and zone gap are
directly comparable. Zone call counts are printed so you can judge whether the
gap estimate is based on enough calls to be reliable.

Usage (after downloading results from Colab):
    python scripts/eval_fairness_val.py

Reads:
    results/runs/main_ppo_plain_s*.json/.pt
    results/runs/main_ppo_fair03_s*.json/.pt
    results/runs/main_ppo_fair05_s*.json/.pt
Never touches test days (seeds 0–99).
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from ambulance_rl.deep_common import VALIDATION_SEEDS
from ambulance_rl.env import AmbulanceEnv
from ambulance_rl.evaluate import run_day
from ambulance_rl.loading import load_policy

RUNS = "results/runs"
# (file tag, display label) — plain must be first so the constraint reference is set first
TAGS = [
    ("plain",  "Plain PPO"),
    ("fair03", "PPO fair w=0.3"),
    ("fair05", "PPO fair w=0.5"),
]
MEAN_SLACK = 0.2   # max allowed excess over plain PPO val mean


def eval_one_seed(json_path):
    """Load one trained model; evaluate on all VALIDATION_SEEDS.

    Returns a dict with:
      mean      – mean response time pooled across the 10 val days
      zone_gap  – max(zone mean) − min(zone mean), from the same pool
      zone_mean – per-zone mean response time (n_zones,)
      zone_counts – number of calls in each zone across the 10 val days
    """
    cfg, policy = load_policy(json_path)
    env = AmbulanceEnv(cfg)

    all_rts, all_zones = [], []
    for s in VALIDATION_SEEDS:
        day = run_day(env, policy, s)
        all_rts.append(day["response_times"])
        all_zones.append(day["zones"])

    rts   = np.concatenate(all_rts)
    zones = np.concatenate(all_zones)
    n_zones = cfg.n_zones

    zone_mean   = np.array([
        float(rts[zones == z].mean()) if np.any(zones == z) else np.nan
        for z in range(n_zones)
    ])
    zone_counts = np.array([int(np.sum(zones == z)) for z in range(n_zones)])
    zone_gap    = float(np.nanmax(zone_mean) - np.nanmin(zone_mean))

    return {
        "mean":        float(rts.mean()),
        "zone_gap":    zone_gap,
        "zone_mean":   zone_mean,
        "zone_counts": zone_counts,
    }


def main():
    all_results = {}      # tag -> list of per-training-seed dicts
    zone_counts_ref = None  # call counts are policy-independent; capture once

    for tag, label in TAGS:
        paths = sorted(glob.glob(os.path.join(RUNS, f"main_ppo_{tag}_s*.json")))
        if not paths:
            print(f"[{label}]: no files found matching main_ppo_{tag}_s*.json — skipping.")
            continue
        print(f"Evaluating {label} ({len(paths)} seeds on {len(VALIDATION_SEEDS)} val days)...",
              flush=True)
        seed_results = [eval_one_seed(p) for p in paths]
        all_results[tag] = {"label": label, "seeds": seed_results}
        if zone_counts_ref is None:
            zone_counts_ref = seed_results[0]["zone_counts"]

    if not all_results:
        sys.exit("No runs found in results/runs/.")

    print()

    # ------------------------------------------------------------------ #
    # Zone call counts (same for every policy — calls are seed-determined)
    # ------------------------------------------------------------------ #
    if zone_counts_ref is not None:
        total_calls = int(zone_counts_ref.sum())
        # Use plain PPO avg zone mean if available, else first tag
        ref_tag = "plain" if "plain" in all_results else next(iter(all_results))
        ref_zone_mean = np.nanmean(
            [d["zone_mean"] for d in all_results[ref_tag]["seeds"]], axis=0
        )
        print(f"Zone call counts on 10 validation days ({total_calls} calls total).")
        print(f"Zone mean response time is from plain PPO (avg over seeds), for reference.")
        print(f"{'Zone':>5}  {'Calls':>6}  {'Plain mean (min)':>18}")
        print("-" * 34)
        for z in range(len(zone_counts_ref)):
            print(f"  {z:>3}  {zone_counts_ref[z]:>6}  {ref_zone_mean[z]:>18.2f}")
        print()

    # ------------------------------------------------------------------ #
    # Per-seed detail for each tag
    # ------------------------------------------------------------------ #
    for tag, r in all_results.items():
        label = r["label"]
        seeds = r["seeds"]
        print(f"{label} ({len(seeds)} seeds):")
        for i, d in enumerate(seeds):
            print(f"  Seed {i}: val mean = {d['mean']:.3f} min   zone gap = {d['zone_gap']:.3f} min")
        avg_mean = float(np.mean([d["mean"]     for d in seeds]))
        avg_gap  = float(np.mean([d["zone_gap"] for d in seeds]))
        print(f"  Average: val mean = {avg_mean:.3f} min   zone gap = {avg_gap:.3f} min")
        # Store averages for the summary and selection
        r["avg_mean"] = avg_mean
        r["avg_gap"]  = avg_gap
        print()

    # ------------------------------------------------------------------ #
    # Side-by-side summary table
    # ------------------------------------------------------------------ #
    print("=" * 56)
    print("Summary (validation days, averages over seeds)")
    print("=" * 56)
    header = f"  {'Setting':<18}  {'Val mean (min)':>14}  {'Zone gap (min)':>14}"
    print(header)
    print("-" * len(header))
    for tag, r in all_results.items():
        print(f"  {r['label']:<18}  {r['avg_mean']:>14.3f}  {r['avg_gap']:>14.3f}")
    print()

    # ------------------------------------------------------------------ #
    # Selection
    # ------------------------------------------------------------------ #
    if "plain" not in all_results:
        print("Cannot apply selection rule: plain PPO results are missing.")
        return

    plain_ref = all_results["plain"]["avg_mean"]
    cutoff    = plain_ref + MEAN_SLACK
    print(f"Reference: plain PPO val mean = {plain_ref:.3f} min")
    print(f"Constraint: candidate val mean <= {plain_ref:.3f} + {MEAN_SLACK} = {cutoff:.3f} min")
    print()

    fair_tags = {t: r for t, r in all_results.items() if t != "plain"}
    eligible  = {t: r for t, r in fair_tags.items() if r["avg_mean"] <= cutoff}

    print("=" * 56)
    print("Selection")
    print("=" * 56)
    for tag, r in fair_tags.items():
        if tag in eligible:
            status = "eligible"
        else:
            excess = r["avg_mean"] - cutoff
            status = f"EXCLUDED — {excess:.3f} min above cutoff"
        print(f"  ppo_{tag}: mean={r['avg_mean']:.3f}  gap={r['avg_gap']:.3f}  [{status}]")

    print()
    if not eligible:
        print("No fairness candidate meets the constraint.")
        print("Options: (a) report both weights as negative results alongside w=1,")
        print("         (b) relax the 0.2 min constraint.")
    else:
        winner = min(eligible, key=lambda t: eligible[t]["avg_gap"])
        losers = [f"ppo_{t}" for t in fair_tags if t != winner]
        print(f"Winner: ppo_{winner}")
        if losers:
            print(f"Remove from analyze.py LABELS: {losers}")
        print(f"Keep in analyze.py LABELS:   ppo_{winner}")


if __name__ == "__main__":
    main()
