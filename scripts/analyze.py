"""Build result tables and figures from everything in results/.

Usage: python scripts/analyze.py
Writes results/summary.md and results/fig_*.png.
"""
import glob
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ambulance_rl.baselines import BASELINES
from ambulance_rl.config import CONFIGS
from ambulance_rl.deep_common import VALIDATION_SEEDS, greedy_policy, mlp
from ambulance_rl.env import AmbulanceEnv
from ambulance_rl.evaluate import TEST_SEEDS, evaluate, run_day
from ambulance_rl.ppo import ActorCritic
from ambulance_rl.tabular_q import TabularQAgent
from ambulance_rl.loading import load_policy

R = "results"
LABELS = {"home": "Return home", "nearest": "Nearest station", "max_coverage": "Max coverage",
          "tabular_plain": "Tabular Q", "dqn_plain": "DQN", "ppo_plain": "PPO",
          "dqn_cov": "DQN + coverage reward", "ppo_cov": "PPO + coverage reward",
          "ppo_raw": "PPO, raw observation (no station features)",
          "ppo_fair": "PPO + fairness reward (time only)",
          "ppo_fair2": "PPO + fairness reward (time and late penalty)",
          "ppo_mask": "PPO, occupied stations masked", "ippo_plain": "Multi-agent PPO (one network per ambulance)",
    "ppo_long12": "PPO, 1.2M steps",
    "ppo_long15": "PPO, 1.5M steps",
    "ppo_ent003": "PPO, entropy 0.003",
    "ppo_fair03": "PPO + fairness reward (w=0.3)",
    "ppo_fair05": "PPO + fairness reward (w=0.5)"}


def ci95(x):
    x = np.asarray(x, float)
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def baseline_results(cfg, seeds, tag):
    path = os.path.join(R, f"baselines_{cfg.name}_{tag}.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    out = {}
    for name, pol in BASELINES.items():
        m = evaluate(cfg, pol, seeds=seeds)
        out[name] = {k: m[k] for k in ("mean", "p90", "pct_within", "zone_mean", "day_means")}
    with open(path, "w") as f:
        json.dump(out, f)
    return out


def tabular_runs(cfg):
    runs = []
    for path in sorted(glob.glob(os.path.join(R, "tabular_q_seed*.json"))):
        agent = TabularQAgent(cfg)
        with open(path) as f:
            agent.q = {tuple(json.loads(k)): np.array(v) for k, v in json.load(f)["q"].items()}
        m = evaluate(cfg, agent.greedy_policy)
        runs.append({"test": {k: m[k] for k in ("mean", "p90", "pct_within", "zone_mean", "day_means")}})
    return runs


def method_row(label, runs, ref):
    """runs: list of dicts with 'test'. Seed-level mean ± CI, plus paired diff vs ref."""
    t = [r["test"] for r in runs]
    zone_gap = [np.nanmax(x["zone_mean"]) - np.nanmin(x["zone_mean"]) for x in t]
    slowest = [np.nanmax(x["zone_mean"]) for x in t]
    days = np.nanmean([x["day_means"] for x in t], axis=0)
    diff = days - np.array(ref["day_means"])
    return (f"| {label} | {np.mean([x['mean'] for x in t]):.2f} ± {ci95([x['mean'] for x in t]):.2f} "
            f"| {np.mean([x['p90'] for x in t]):.2f} | {np.mean([x['pct_within'] for x in t]):.1f} "
            f"| {np.mean(slowest):.2f} | {np.mean(zone_gap):.2f} | {diff.mean():+.2f} ± {ci95(diff):.2f} | {len(t)} |")


def baseline_row(label, m, ref):
    gap = np.nanmax(m["zone_mean"]) - np.nanmin(m["zone_mean"])
    diff = np.array(m["day_means"]) - np.array(ref["day_means"])
    d = "—" if m is ref else f"{diff.mean():+.2f} ± {ci95(diff):.2f}"
    return (f"| {label} | {m['mean']:.2f} | {m['p90']:.2f} | {m['pct_within']:.1f} "
            f"| {np.nanmax(m['zone_mean']):.2f} | {gap:.2f} | {d} | — |")


def actions_by_hour(cfg, policy, seeds):
    counts = np.zeros((cfg.n_stations, 24))
    env = AmbulanceEnv(cfg)

    def recording(obs, sim):
        a = policy(obs, sim)
        counts[a, sim.hour] += 1
        return a
    for s in seeds:
        run_day(env, recording, s)
    return counts / np.maximum(counts.sum(axis=0, keepdims=True), 1)


def main():
    runs = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(R, "runs", "*.json"))):
        with open(path) as f:
            d = json.load(f)
        d["path"] = path
        a = d["args"]
        runs[(a["config"], f"{a['algo']}_{a['tag']}")].append(d)

    lines = ["# Results", "",
             "Test set: the same 100 simulated days for every method. Learned methods: mean ± 95% CI "
             "over training seeds. *Slowest zone* = mean response time in the worst-served zone. *Zone gap* = slowest zone mean − fastest zone mean. "
             "*vs max coverage* = paired per-day difference in mean response time "
             "(negative = faster than max coverage), ± 95% CI over the 100 days.", ""]
    for cname in ("tiny", "main", "big", "nyc"):
        methods = {k[1]: v for k, v in runs.items() if k[0] == cname}
        if cname == "tiny" and glob.glob(os.path.join(R, "tabular_q_seed*.json")):
            methods = {"tabular_plain": tabular_runs(CONFIGS["tiny"]()), **methods}
        if not methods:
            continue
        cfg = CONFIGS[cname]()
        base = baseline_results(cfg, TEST_SEEDS, "test")
        ref = base["max_coverage"]
        lines += [f"## {cname} city", "",
                  "| Method | Mean (min) | p90 (min) | ≤ 8 min (%) | Slowest zone (min) | Zone gap (min) | vs max coverage (min) | Seeds |",
                  "|---|---|---|---|---|---|---|---|"]
        lines += [baseline_row(LABELS[n], m, ref) for n, m in base.items()]
        order = [k for k in LABELS if k in methods]
        lines += [method_row(LABELS[k], methods[k], ref) for k in order]
        lines.append("")

        # Learning curves on validation days.
        deep = [k for k in order if k != "tabular_plain"]
        if deep:
            vbase = baseline_results(cfg, VALIDATION_SEEDS, "validation")
            fig, ax = plt.subplots(figsize=(7, 4))
            for i, k in enumerate(deep):
                curves = [np.array(r["val_curve"]).reshape(-1, 2) for r in methods[k]]
                if min(len(c) for c in curves) == 0:
                    continue
                n = min(len(c) for c in curves)
                x = curves[0][:n, 0]
                y = np.array([c[:n, 1] for c in curves])
                ax.plot(x, y.mean(0), color=f"C{i}", label=LABELS[k])
                ax.fill_between(x, y.min(0), y.max(0), color=f"C{i}", alpha=0.2)
            for n, m in vbase.items():
                ax.axhline(m["mean"], ls="--", lw=1, color="gray")
                ax.text(ax.get_xlim()[1], m["mean"], f" {LABELS[n]}", va="center", fontsize=8)
            ax.set_xlabel("training decisions")
            ax.set_ylabel("mean response time on validation days (min)")
            ax.set_title(f"{cname} city: learning curves (line = mean, band = min–max over seeds)",
                         fontsize=10)
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(os.path.join(R, f"fig_learning_{cname}.png"), dpi=150)
            plt.close(fig)

        # Best learned method: per-zone map and where it sends ambulances by hour.
        if cname != "tiny" and deep:
            deep_best = [k for k in deep if k.endswith(("_plain", "_cov", "_mask"))]
            best = min(deep_best, key=lambda k: np.mean([r["test"]["mean"] for r in methods[k]]))
            best_run = min(methods[best], key=lambda r: r["args"]["seed"])
            pol = load_policy(best_run["path"])[1]
            lines += [f"Best learned method on {cname}: **{LABELS[best]}** "
                      f"(figures use seed {best_run['args']['seed']}).", ""]

            fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
            zm = [np.array(ref["zone_mean"]), np.mean([r["test"]["zone_mean"] for r in methods[best]], axis=0)]
            vmin, vmax = np.nanmin(zm), np.nanmax(zm)
            for ax, z, title in zip(axes, zm, ["Max coverage", LABELS[best]]):
                im = ax.imshow(z.reshape(cfg.zone_rows, cfg.zone_cols), vmin=vmin, vmax=vmax, cmap="viridis_r")
                for (i, j), v in np.ndenumerate(z.reshape(cfg.zone_rows, cfg.zone_cols)):
                    ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=8, color="w")
                ax.set_title(title, fontsize=10)
                ax.set_xticks([]); ax.set_yticks([])
            fig.colorbar(im, ax=axes, label="mean response time (min)")
            fig.suptitle(f"{cname} city: mean response time by zone (test days)", fontsize=10)
            fig.savefig(os.path.join(R, f"fig_zones_{cname}.png"), dpi=150, bbox_inches="tight")
            plt.close(fig)

            fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
            for ax, p, title in zip(axes, [BASELINES["max_coverage"], pol], ["Max coverage", LABELS[best]]):
                share = actions_by_hour(cfg, p, TEST_SEEDS[:50])
                im = ax.imshow(share, aspect="auto", cmap="Blues", vmin=0, vmax=1)
                ax.set_title(title, fontsize=10)
                ax.set_xlabel("hour of day")
            axes[0].set_ylabel("station")
            fig.colorbar(im, ax=axes, label="share of freed ambulances sent there")
            fig.suptitle(f"{cname} city: where freed ambulances are sent, by hour", fontsize=10)
            fig.savefig(os.path.join(R, f"fig_stations_by_hour_{cname}.png"), dpi=150, bbox_inches="tight")
            plt.close(fig)

    with open(os.path.join(R, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
