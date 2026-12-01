"""Train tabular SMDP Q-learning on the tiny city with several seeds and compare
it with the baselines on the same 100 test days.

Usage: python scripts/train_tabular.py --episodes 10000 --n-seeds 5
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from ambulance_rl.config import tiny_config
from ambulance_rl.baselines import BASELINES
from ambulance_rl.evaluate import evaluate, format_row, HEADER
from ambulance_rl.metrics import paired_difference
from ambulance_rl.tabular_q import train


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=10000)
    p.add_argument("--n-seeds", type=int, default=5)
    p.add_argument("--alpha", type=float, default=None,
                   help="constant step size; default is 1/visits**0.7 per (state, action)")
    p.add_argument("--gamma", type=float, default=0.995, help="discount per minute")
    p.add_argument("--coverage-weight", type=float, default=0.0)
    p.add_argument("--out", default="results")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    cfg = tiny_config(coverage_weight=args.coverage_weight)

    results, curves, tables, base_metrics = {}, [], [], {}
    print(HEADER)
    for name, policy in BASELINES.items():
        m = evaluate(cfg, policy)
        base_metrics[name] = m
        results[name] = {k: m[k] for k in ("mean", "p90", "pct_within", "day_mean_ci95")}
        print(format_row(name, m))

    seed_metrics = []
    for seed in range(args.n_seeds):
        agent, curve = train(cfg, episodes=args.episodes, seed=seed,
                             alpha=args.alpha, gamma=args.gamma)
        agent.unseen = 0
        m = evaluate(cfg, agent.greedy_policy)
        seed_metrics.append(m)
        curves.append(curve)
        agent.save(os.path.join(args.out, f"tabular_q_seed{seed}.json"))
        tables.append({str(k): [round(x, 2) for x in v] for k, v in agent.q.items()})
        print(format_row(f"tabular_q s{seed}", m) + f"   unseen states at test: {agent.unseen}")

    # Across training seeds: mean and 95% CI of each seed's test-set result.
    summary = {}
    for key in ("mean", "p90", "pct_within"):
        vals = np.array([m[key] for m in seed_metrics])
        ci = 1.96 * vals.std(ddof=1) / np.sqrt(len(vals)) if len(vals) > 1 else 0.0
        summary[key] = [float(vals.mean()), float(ci)]
    results["tabular_q"] = summary
    print(f"\ntabular_q over {args.n_seeds} seeds: mean {summary['mean'][0]:.2f} ± "
          f"{summary['mean'][1]:.2f} min, p90 {summary['p90'][0]:.2f}, "
          f"≤8 min {summary['pct_within'][0]:.1f}%")

    # Paired comparison against each baseline on the same 100 test days (seed 0..n pooled
    # by averaging each day's result over training seeds).
    q_days = {"day_means": list(np.nanmean([m["day_means"] for m in seed_metrics], axis=0))}
    print("\nPaired difference, tabular_q minus baseline (negative = Q-learning faster):")
    results["paired_vs_baselines"] = {}
    for name, m in base_metrics.items():
        d, ci = paired_difference(q_days, m)
        results["paired_vs_baselines"][name] = [d, ci]
        print(f"  vs {name:<13} {d:+.2f} ± {ci:.2f} min")

    np.save(os.path.join(args.out, "tabular_training_curves.npy"), np.array(curves))
    with open(os.path.join(args.out, "tabular_tiny.json"), "w") as f:
        json.dump({"args": vars(args), "results": results, "q_tables": tables}, f, indent=1)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        k = min(500, len(curves[0]) // 5)
        smooth = np.array([np.convolve(c, np.ones(k) / k, mode="valid") for c in curves])
        x = np.arange(smooth.shape[1]) + k
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(x, smooth.mean(axis=0), color="C0", label=f"Q-learning (mean of {len(curves)} seeds)")
        ax.fill_between(x, smooth.min(axis=0), smooth.max(axis=0), color="C0", alpha=0.25,
                        label="min-max over seeds")
        for name in BASELINES:
            ax.axhline(results[name]["mean"], ls="--", lw=1, color="gray")
            ax.text(x[-1], results[name]["mean"], f" {name}", va="center", fontsize=8)
        ax.set_xlabel("training episode (day)")
        ax.set_ylabel(f"mean response time (min),\n{k}-day moving average")
        ax.set_title("Tabular SMDP Q-learning, tiny city\n(training days, includes exploration; dashed = baselines on test days)", fontsize=10)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "tabular_learning_curve.png"), dpi=150)
    except ImportError:
        pass


if __name__ == "__main__":
    main()
