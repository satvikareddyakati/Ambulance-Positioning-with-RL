"""Generate all figures for the final report.

Reads from results/ (the final run output).
Writes to report/figures/.

Figures that compare methods compute their numbers from the run files in
results/runs/, so they stay in sync with results/summary.md.

Usage: python scripts/make_report_figures.py
"""
import glob
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from ambulance_rl.baselines import BASELINES
from ambulance_rl.config import CONFIGS, main_config, big_config
from ambulance_rl.deep_common import VALIDATION_SEEDS, greedy_policy
from ambulance_rl.env import AmbulanceEnv
from ambulance_rl.evaluate import TEST_SEEDS, evaluate, run_day
from ambulance_rl.loading import load_policy

RESULTS = "results"
RUNS    = os.path.join(RESULTS, "runs")
OUT     = "report/figures"
os.makedirs(OUT, exist_ok=True)

# ── consistent style ──────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":      "sans-serif",
    "font.size":        9,
    "axes.titlesize":   10,
    "axes.labelsize":   9,
    "legend.fontsize":  8,
    "xtick.labelsize":  8,
    "ytick.labelsize":  8,
    "axes.spines.top":  False,
    "axes.spines.right":False,
    "figure.dpi":       150,
})

# Pastel palette — consistent across all figures
C = {
    "dqn":        "#7bafd4",   # steel blue
    "dqn_cov":    "#a8d8a8",   # sage green
    "ppo":        "#f4a460",   # sandy orange
    "ppo_cov":    "#c77dba",   # mauve
    "ppo_raw":    "#e8a09a",   # dusty rose
    "ppo_fair":   "#b5c4e2",   # periwinkle
    "ippo":       "#f7c97e",   # peach
    "home":       "#aaaaaa",   # medium gray
    "nearest":    "#cccccc",   # light gray
    "max_cov":    "#555555",   # dark gray
    "ablation":   "#d4a5c9",   # lavender
}


# ── helpers ──────────────────────────────────────────────────────────────────

def load_runs(pattern):
    """Return list of dicts loaded from JSON files matching pattern in RUNS/."""
    out = []
    for p in sorted(glob.glob(os.path.join(RUNS, pattern))):
        with open(p) as f:
            d = json.load(f)
        d["path"] = p
        out.append(d)
    return out


def val_baselines(cfg):
    path = os.path.join(RESULTS, f"baselines_{cfg.name}_validation.json")
    with open(path) as f:
        return json.load(f)


def test_baselines(cfg):
    path = os.path.join(RESULTS, f"baselines_{cfg.name}_test.json")
    with open(path) as f:
        return json.load(f)


def ci95(x):
    x = np.asarray(x, float)
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def zone_gap(zone_mean):
    zm = np.asarray(zone_mean, float)
    return float(np.nanmax(zm) - np.nanmin(zm))


def actions_by_hour(cfg, policy, seeds):
    counts = np.zeros((cfg.n_stations, 24))
    env = AmbulanceEnv(cfg)
    def rec(obs, sim):
        a = policy(obs, sim)
        counts[a, sim.hour] += 1
        return a
    for s in seeds:
        run_day(env, rec, s)
    return counts / np.maximum(counts.sum(axis=0, keepdims=True), 1)


def save(fig, name):
    p = os.path.join(OUT, name)
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {p}")


# ── Figure 1: main city learning curves (clean 7-curve subset) ───────────────

def fig_learning_main():
    cfg    = main_config()
    vbase  = val_baselines(cfg)
    subset = [
        ("main_dqn_plain_s*.json",  "DQN",                           C["dqn"],      "-"),
        ("main_ppo_plain_s*.json",  "PPO",                           C["ppo"],      "-"),
        ("main_dqn_cov_s*.json",    "DQN + coverage reward",         C["dqn_cov"],  "-"),
        ("main_ppo_cov_s*.json",    "PPO + coverage reward",         C["ppo_cov"],  "-"),
        ("main_ppo_raw_s*.json",    "PPO, no station features",      C["ppo_raw"],  "--"),
        ("main_ppo_fair_s*.json",   "PPO + fairness v1 (w=1)",       C["ppo_fair"], "--"),
        ("main_ippo_plain_s*.json", "Multi-agent PPO",               C["ippo"],     "--"),
    ]
    fig, ax = plt.subplots(figsize=(7, 4))
    for pat, label, color, ls in subset:
        runs = load_runs(pat)
        if not runs:
            continue
        curves = [np.array(r["val_curve"]).reshape(-1, 2) for r in runs]
        n = min(len(c) for c in curves)
        x = curves[0][:n, 0]
        y = np.array([c[:n, 1] for c in curves])
        ax.plot(x, y.mean(0), color=color, ls=ls, lw=1.5, label=label)
        ax.fill_between(x, y.min(0), y.max(0), color=color, alpha=0.15)

    for name, m in vbase.items():
        display = {"home": "Return home", "nearest": "Nearest station",
                   "max_coverage": "Max coverage"}.get(name, name)
        clr = {"home": C["home"], "nearest": C["nearest"],
               "max_coverage": C["max_cov"]}.get(name, "gray")
        ax.axhline(m["mean"], ls=":", lw=1, color=clr)
        ax.text(6e5, m["mean"] + 0.08, display, va="bottom",
                ha="center", fontsize=7, color=clr)

    ax.set_xlabel("training decisions")
    ax.set_ylabel("mean response time on\nvalidation days (min)")
    ax.set_title("Main city: learning curves (mean ± min-max over seeds)")
    ax.legend(loc="upper right", framealpha=0.9)
    ax.set_xlim(left=0)
    fig.tight_layout()
    save(fig, "learning_main.png")


# ── Figure 2: big city learning curves (600k, 1.5M and masked PPO) ──────────

def fig_learning_big():
    cfg   = big_config()
    vbase = val_baselines(cfg)

    fig, ax = plt.subplots(figsize=(7, 4))

    for pat, label, color in [
        ("big_ppo_plain_s*.json",  "PPO (600k steps, 3 seeds)",                     "#1f77b4"),
        ("big_ppo_long15_s*.json", "PPO (1.5M steps, 5 seeds)",                     "#2ca02c"),
        ("big_ppo_mask_s*.json",   "PPO, occupied stations masked (600k, 5 seeds)", "#ff7f0e"),
    ]:
        runs = load_runs(pat)
        if not runs:
            continue
        curves = [np.array(r["val_curve"]).reshape(-1, 2) for r in runs]
        n = min(len(c) for c in curves)
        x = curves[0][:n, 0]
        y = np.array([c[:n, 1] for c in curves])
        ax.plot(x, y.mean(0), color=color, lw=1.8, label=label)
        ax.fill_between(x, y.min(0), y.max(0), color=color, alpha=0.18)

    for name, m in vbase.items():
        display = {"home": "Return home", "nearest": "Nearest station",
                   "max_coverage": "Max coverage"}.get(name, name)
        ax.axhline(m["mean"], ls="--", lw=1, color="gray")
        ax.text(1.52e6, m["mean"], display, va="center", ha="left",
                fontsize=7, color="#333333", clip_on=False)

    ax.set_xlabel("training decisions")
    ax.set_ylabel("mean response time on\nvalidation days (min)")
    ax.set_title("Big city: learning curves (line = mean, band = min-max over seeds)")
    ax.legend(loc="upper right", framealpha=0.9)
    ax.set_xlim(0, 1.5e6)   # baseline labels sit just right of the axes
    fig.tight_layout()
    save(fig, "learning_big.png")


# ── Figure 3: main city zone map (copy from new results) ─────────────────────

def fig_zones_main():
    shutil.copy(os.path.join(RESULTS, "fig_zones_main.png"),
                os.path.join(OUT, "zones_main.png"))
    print(f"  copied zones_main.png")


# ── Figure 4: big city zone map (max coverage, 1.5M PPO, masked PPO) ────────

def fig_zones_big():
    cfg  = big_config()
    bref = test_baselines(cfg)
    panels = [
        ("Max coverage", np.array(bref["max_coverage"]["zone_mean"])),
        ("PPO (1.5M steps)", np.nanmean(
            [r["test"]["zone_mean"] for r in load_runs("big_ppo_long15_s*.json")], axis=0)),
        ("PPO, occupied stations\nmasked (600k steps)", np.nanmean(
            [r["test"]["zone_mean"] for r in load_runs("big_ppo_mask_s*.json")], axis=0)),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6))
    vmin = np.nanmin([zm for _, zm in panels])
    vmax = np.nanmax([zm for _, zm in panels])
    for ax, (title, zm) in zip(axes, panels):
        grid = zm.reshape(cfg.zone_rows, cfg.zone_cols)
        im = ax.imshow(grid, vmin=vmin, vmax=vmax, cmap="viridis_r")
        for (i, j), v in np.ndenumerate(grid):
            ax.text(j, i, f"{v:.1f}", ha="center", va="center",
                    fontsize=8, color="w")
        ax.set_title(title, fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=axes, label="mean response time (min)")
    fig.suptitle("Big city: mean response time by zone (test days, mean over seeds)",
                 fontsize=10)
    save(fig, "zones_big.png")


# ── Figure 5: main city station-by-hour (copy from new results) ──────────────

def fig_stations_main():
    shutil.copy(os.path.join(RESULTS, "fig_stations_by_hour_main.png"),
                os.path.join(OUT, "stations_main.png"))
    print(f"  copied stations_main.png")


# ── Figure 6: big city station-by-hour (max coverage vs masked PPO s0) ──────

def fig_stations_big():
    cfg = big_config()
    _, pol_mask = load_policy(os.path.join(RUNS, "big_ppo_mask_s0.json"))
    pol_maxcov  = BASELINES["max_coverage"]

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, pol, title in zip(
            axes,
            [pol_maxcov, pol_mask],
            ["Max coverage", "PPO, occupied stations masked (seed 0)"]):
        share = actions_by_hour(cfg, pol, TEST_SEEDS[:50])
        im = ax.imshow(share, aspect="auto", cmap="Blues", vmin=0, vmax=1)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("hour of day")
        ax.set_xticks(range(0, 24, 4))
    axes[0].set_yticks(range(0, cfg.n_stations, 2))
    axes[0].set_ylabel("station index")
    fig.colorbar(im, ax=axes, label="share of freed ambulances sent there")
    fig.suptitle("Big city: where freed ambulances are sent, by hour",
                 fontsize=10)
    save(fig, "stations_big.png")


# ── Figure 7: speed vs fairness scatter (main city, all methods) ─────────────

def fig_speed_fairness():
    """Every method is in the legend, so no labels overlap in the cluster."""
    cfg  = main_config()
    bref = test_baselines(cfg)

    points = []   # (label, mean, mean_ci, gap, gap_ci, color, marker)
    for key, label, color in [
        ("home",         "Return home",     C["home"]),
        ("nearest",      "Nearest station", C["nearest"]),
        ("max_coverage", "Max coverage",    C["max_cov"]),
    ]:
        m = bref[key]
        points.append((label, m["mean"], 0, zone_gap(m["zone_mean"]), 0, color, "D"))

    learned = [
        ("main_dqn_plain_s*.json",  "DQN",                       C["dqn"],    "o"),
        ("main_ppo_plain_s*.json",  "PPO (600k steps)",          C["ppo"],    "o"),
        ("main_dqn_cov_s*.json",    "DQN + coverage reward",     "#6fbf6f",   "o"),
        ("main_ppo_cov_s*.json",    "PPO + coverage reward",     C["ppo_cov"],"o"),
        ("main_ppo_raw_s*.json",    "PPO, no station features",  C["ppo_raw"],"^"),
        ("main_ppo_fair_s*.json",   "PPO + fairness v1 (w=1)",   "#6f8fd0",   "^"),
        ("main_ppo_fair2_s*.json",  "PPO + fairness v2 (w=1)",   "#2b4fa0",   "P"),
        ("main_ippo_plain_s*.json", "Multi-agent PPO",           "#e0a030",   "^"),
        ("main_ppo_long12_s*.json", "PPO (1.2M steps)",          "#a0522d",   "v"),
        ("main_ppo_ent003_s*.json", "PPO, entropy 0.003",        "#8b5a9f",   "v"),
        ("main_ppo_fair03_s*.json", "PPO + fairness v1 (w=0.3)", "#d4a5c9",   "v"),
        ("main_ppo_fair05_s*.json", "PPO + fairness v1 (w=0.5)", "#b07aa1",   "v"),
    ]
    for pat, label, color, marker in learned:
        runs = load_runs(pat)
        if not runs:
            continue
        means = [r["test"]["mean"] for r in runs]
        gaps  = [zone_gap(r["test"]["zone_mean"]) for r in runs]
        points.append((label, np.mean(means), ci95(means),
                       np.mean(gaps), ci95(gaps), color, marker))

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for label, mx, mci, g, gci, color, marker in points:
        ax.errorbar(mx, g, xerr=mci or None, yerr=gci or None, fmt=marker,
                    color=color, ms=7, capsize=3, lw=1, label=label,
                    zorder=3 if marker == "D" else 4)
    xs = [pt[1] for pt in points]
    ax.set_xlim(min(xs) - 0.12, max(xs) + 0.1)
    ax.set_xlabel("mean response time (min)  (left = faster)")
    ax.set_ylabel("zone gap = slowest zone mean\nminus fastest zone mean (min)  (down = fairer)")
    ax.set_title("Main city: speed-fairness tradeoff (error bars = 95% CI over seeds)")
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5),
              frameon=False)
    fig.tight_layout()
    save(fig, "speed_fairness.png")


# ── Figure 8: paired difference bar chart (main city, all methods) ───────────

def fig_paired_diff():
    """Paired per-day difference vs max coverage, computed from the run files."""
    cfg  = main_config()
    bref = test_baselines(cfg)
    ref  = np.array(bref["max_coverage"]["day_means"])

    methods = []   # (label, diff, ci, color, hatch)
    for key, label, color in [("nearest", "Nearest station", C["nearest"]),
                              ("home",    "Return home",     C["home"])]:
        d = np.array(bref[key]["day_means"]) - ref
        methods.append((label, d.mean(), ci95(d), color, ""))
    for pat, label, color, hatch in [
        ("main_ppo_raw_s*.json",    "PPO, no station features",  C["ppo_raw"],  "//"),
        ("main_dqn_plain_s*.json",  "DQN",                       C["dqn"],      ""),
        ("main_ppo_fair2_s*.json",  "PPO + fairness v2 (w=1)",   C["ppo_fair"], "xx"),
        ("main_ippo_plain_s*.json", "Multi-agent PPO",           C["ippo"],     "//"),
        ("main_ppo_fair03_s*.json", "PPO + fairness v1 (w=0.3)", C["ablation"], ".."),
        ("main_dqn_cov_s*.json",    "DQN + coverage reward",     C["dqn_cov"],  ""),
        ("main_ppo_fair_s*.json",   "PPO + fairness v1 (w=1)",   C["ppo_fair"], "//"),
        ("main_ppo_ent003_s*.json", "PPO, entropy 0.003",        C["ablation"], ".."),
        ("main_ppo_plain_s*.json",  "PPO (600k steps)",          C["ppo"],      ""),
        ("main_ppo_fair05_s*.json", "PPO + fairness v1 (w=0.5)", C["ablation"], ".."),
        ("main_ppo_long12_s*.json", "PPO (1.2M steps)",          C["ablation"], ".."),
        ("main_ppo_cov_s*.json",    "PPO + coverage reward",     C["ppo_cov"],  ""),
    ]:
        runs = load_runs(pat)
        if not runs:
            continue
        days = np.nanmean([r["test"]["day_means"] for r in runs], axis=0)
        d = days - ref
        methods.append((label, d.mean(), ci95(d), color, hatch))
    methods.sort(key=lambda m: -m[1])   # worst at top

    fig, ax = plt.subplots(figsize=(7, 5.3))
    y = np.arange(len(methods))
    bars = ax.barh(y, [m[1] for m in methods], xerr=[m[2] for m in methods],
                   color=[m[3] for m in methods], height=0.6, capsize=4,
                   error_kw=dict(lw=1.2, capthick=1.2), align="center")
    for bar, m in zip(bars, methods):
        if m[4]:
            bar.set_hatch(m[4])
            bar.set_edgecolor("#666666")
    for i, m in enumerate(methods):
        if abs(m[1]) <= m[2]:   # CI includes zero
            ax.text(m[1] + m[2] + 0.02, i, "*", va="center", fontsize=10,
                    color="#555555")
    ax.axvline(0, color="black", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels([m[0] for m in methods], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(-0.3, 1.5)
    ax.set_xlabel("mean response time vs max coverage (min)\n"
                  "positive = slower than max coverage, negative = faster")
    ax.set_title("Main city: paired difference versus max coverage\n"
                 "(bars = point estimate, whiskers = 95% CI over 100 test days)")
    ax.legend(handles=[
        mpatches.Patch(facecolor=C["home"], label="Baselines"),
        mpatches.Patch(facecolor=C["ppo"],  label="Core methods (solid)"),
        mpatches.Patch(facecolor="white", edgecolor="#666666", hatch="//",
                       label="Ablations (hatched)"),
    ], fontsize=7, loc="lower right")
    fig.tight_layout()
    save(fig, "paired_diff.png")


# ── Misc: copy unchanged figures ──────────────────────────────────────────────

def copy_unchanged():
    pairs = [
        ("fig_learning_tiny.png",        "learning_tiny.png"),
        ("tabular_learning_curve.png",   "tabular_learning.png"),
        ("fig_zones_main.png",           "zones_main.png"),
        ("fig_stations_by_hour_main.png","stations_main.png"),
    ]
    for src, dst in pairs:
        shutil.copy(os.path.join(RESULTS, src), os.path.join(OUT, dst))
        print(f"  copied {dst}")


# ── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Generating report figures...")
    print("1. Main city learning curves")
    fig_learning_main()
    print("2. Big city learning curves")
    fig_learning_big()
    print("3. Big city zone map (max coverage, 1.5M PPO, masked PPO)")
    fig_zones_big()
    print("4. Big city station-by-hour (max coverage vs masked PPO seed 0)")
    fig_stations_big()
    print("5. Speed-fairness scatter plot")
    fig_speed_fairness()
    print("6. Paired difference bar chart")
    fig_paired_diff()
    print("7. Copying unchanged figures")
    copy_unchanged()
    print(f"\nAll figures written to {OUT}/")
    print("Files:")
    for f in sorted(os.listdir(OUT)):
        print(f"  {f}")
