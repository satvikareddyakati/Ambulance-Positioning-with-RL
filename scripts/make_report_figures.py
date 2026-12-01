"""Generate all figures for the final report.

Reads from results/ (the final run output).
Writes to report/figures/.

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
        ("main_ppo_fair_s*.json",   "PPO + fairness reward (w=1)",   C["ppo_fair"], "--"),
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


# ── Figure 2: big city learning curves (600k PPO vs 1.5M PPO) ───────────────

def fig_learning_big():
    cfg   = big_config()
    vbase = val_baselines(cfg)

    fig, ax = plt.subplots(figsize=(7, 4))

    for pat, label, color in [
        ("big_ppo_plain_s*.json",  "PPO (600k steps, 3 seeds)",    C["dqn"]),
        ("big_ppo_long15_s*.json", "PPO (1.5M steps, 5 seeds)",    C["ppo"]),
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
        clr = {"home": C["home"], "nearest": C["nearest"],
               "max_coverage": C["max_cov"]}.get(name, "gray")
        ax.axhline(m["mean"], ls=":", lw=1, color=clr)
        ax.text(1.45e6, m["mean"] + 0.15, display, va="bottom",
                ha="right", fontsize=7, color=clr)

    ax.set_xlabel("training decisions")
    ax.set_ylabel("mean response time on\nvalidation days (min)")
    ax.set_title("Big city: learning curves (mean ± min-max over seeds)")
    ax.legend(loc="upper right", framealpha=0.9)
    ax.set_xlim(left=0)
    fig.tight_layout()
    save(fig, "learning_big.png")


# ── Figure 3: main city zone map (copy from new results) ─────────────────────

def fig_zones_main():
    shutil.copy(os.path.join(RESULTS, "fig_zones_main.png"),
                os.path.join(OUT, "zones_main.png"))
    print(f"  copied zones_main.png")


# ── Figure 4: big city zone map (regenerated from ppo_long15, 5 seeds) ───────

def fig_zones_big():
    cfg  = big_config()
    bref = test_baselines(cfg)
    ref_zm = np.array(bref["max_coverage"]["zone_mean"])

    runs = load_runs("big_ppo_long15_s*.json")
    best_zm = np.nanmean([r["test"]["zone_mean"] for r in runs], axis=0)

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
    vmin = np.nanmin([ref_zm, best_zm])
    vmax = np.nanmax([ref_zm, best_zm])
    titles = ["Max coverage", "PPO (1.5M steps)"]
    for ax, zm, title in zip(axes, [ref_zm, best_zm], titles):
        im = ax.imshow(zm.reshape(cfg.zone_rows, cfg.zone_cols),
                       vmin=vmin, vmax=vmax, cmap="viridis_r")
        for (i, j), v in np.ndenumerate(zm.reshape(cfg.zone_rows, cfg.zone_cols)):
            ax.text(j, i, f"{v:.1f}", ha="center", va="center",
                    fontsize=8, color="w")
        ax.set_title(title, fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=axes, label="mean response time (min)")
    fig.suptitle("Big city: mean response time by zone (test days)", fontsize=10)
    fig.savefig(os.path.join(OUT, "zones_big.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved report/figures/zones_big.png")


# ── Figure 5: main city station-by-hour (copy from new results) ──────────────

def fig_stations_main():
    shutil.copy(os.path.join(RESULTS, "fig_stations_by_hour_main.png"),
                os.path.join(OUT, "stations_main.png"))
    print(f"  copied stations_main.png")


# ── Figure 6: big city station-by-hour (regenerated from ppo_long15 s0) ──────

def fig_stations_big():
    cfg = big_config()
    json_path = os.path.join(RUNS, "big_ppo_long15_s0.json")
    _, pol_long15 = load_policy(json_path)
    pol_maxcov    = BASELINES["max_coverage"]

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, pol, title in zip(
            axes,
            [pol_maxcov, pol_long15],
            ["Max coverage", "PPO (1.5M steps, seed 0)"]):
        share = actions_by_hour(cfg, pol, TEST_SEEDS[:50])
        im = ax.imshow(share, aspect="auto", cmap="Blues", vmin=0, vmax=1)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("hour of day")
    axes[0].set_ylabel("station index")
    fig.colorbar(im, ax=axes, label="share of freed ambulances sent there")
    fig.suptitle("Big city: where freed ambulances are sent, by hour",
                 fontsize=10)
    fig.savefig(os.path.join(OUT, "stations_big.png"), dpi=150,
                bbox_inches="tight")
    plt.close(fig)
    print(f"  saved report/figures/stations_big.png")


# ── Figure 7: speed vs fairness scatter (main city, all methods) ─────────────

def fig_speed_fairness():
    # Data: (label, mean, mean_ci, zone_gap, zone_gap_ci, marker, color)
    # Baselines: no CI, square marker; learned: circle or triangle
    cfg  = main_config()
    bref = test_baselines(cfg)

    rows = []
    # Baselines
    base_style = dict(marker="s", ms=7, lw=0)
    for key, label, color in [
        ("home",         "Return home",     C["home"]),
        ("nearest",      "Nearest station", C["nearest"]),
        ("max_coverage", "Max coverage",    C["max_cov"]),
    ]:
        m  = bref[key]
        zm = np.array(m["zone_mean"], dtype=float)
        rows.append(dict(label=label, mean=m["mean"], mean_ci=0,
                         gap=zone_gap(zm), gap_ci=0,
                         color=color, marker="D", ms=7, zorder=3))

    # Learned methods: compute gap CI from per-seed zone_means in JSONs
    learned = [
        ("main_dqn_plain_s*.json",  "DQN",                       C["dqn"],      "o"),
        ("main_ppo_plain_s*.json",  "PPO (600k steps)",          C["ppo"],      "o"),
        ("main_dqn_cov_s*.json",    "DQN + coverage reward",     C["dqn_cov"], "o"),
        ("main_ppo_cov_s*.json",    "PPO + coverage reward",     C["ppo_cov"], "o"),
        ("main_ppo_raw_s*.json",    "PPO, no station features",  C["ppo_raw"], "^"),
        ("main_ppo_fair_s*.json",   "PPO + fairness (w=1)",      C["ppo_fair"],"^"),
        ("main_ippo_plain_s*.json", "Multi-agent PPO",           C["ippo"],    "^"),
        ("main_ppo_long12_s*.json", "PPO (1.2M steps)",          C["ablation"],"v"),
        ("main_ppo_ent003_s*.json", "PPO, entropy 0.003",        C["ablation"],"v"),
        ("main_ppo_fair03_s*.json", "PPO + fairness (w=0.3)",    C["ablation"],"v"),
        ("main_ppo_fair05_s*.json", "PPO + fairness (w=0.5)",    C["ablation"],"v"),
    ]
    for pat, label, color, marker in learned:
        runs = load_runs(pat)
        if not runs:
            continue
        means = [r["test"]["mean"] for r in runs]
        gaps  = [zone_gap(r["test"]["zone_mean"]) for r in runs]
        rows.append(dict(
            label=label,
            mean=np.mean(means), mean_ci=ci95(means),
            gap=np.mean(gaps),   gap_ci=ci95(gaps),
            color=color, marker=marker, ms=7, zorder=4,
        ))

    fig, ax = plt.subplots(figsize=(7, 5))
    for r in rows:
        ax.errorbar(r["mean"], r["gap"],
                    xerr=r["mean_ci"] if r["mean_ci"] else None,
                    yerr=r["gap_ci"]  if r["gap_ci"]  else None,
                    fmt=r["marker"], color=r["color"],
                    ms=r["ms"], capsize=3, lw=1, zorder=r["zorder"])
        # Offset labels to avoid overlap — nudge up for most points
        xoff, yoff = 0.03, 0.08
        if r["label"] in ("Return home", "Nearest station"):
            xoff, yoff = 0.03, -0.15
        if r["label"] == "PPO, no station features":
            xoff, yoff = 0.03, 0.08
        if r["label"] == "Max coverage":
            xoff, yoff = -0.03, 0.10
        ax.text(r["mean"] + xoff, r["gap"] + yoff, r["label"],
                fontsize=7, va="bottom", ha="left",
                color="#333333")

    # Legend for marker types
    legend_elements = [
        mpatches.Patch(color="#aaaaaa", label="Baselines (◆)"),
        mpatches.Patch(color=C["ppo"],  label="Core learned methods (●)"),
        mpatches.Patch(color=C["ablation"], label="Ablations (▼/▲)"),
    ]
    ax.legend(handles=legend_elements, fontsize=7, loc="upper right")
    ax.set_xlabel("mean response time (min)")
    ax.set_ylabel("zone gap = slowest zone mean\nminus fastest zone mean (min)")
    ax.set_title("Main city: speed-fairness tradeoff\n"
                 "(better = lower-left; error bars = 95% CI)")
    ax.invert_xaxis()   # lower mean is better (further left = worse)
    # Un-invert: x-axis low = fast = good, so do NOT invert
    ax.invert_xaxis()   # cancel: keep x as low-mean = right side
    ax.set_xlim(ax.get_xlim()[0] + 0.1, ax.get_xlim()[1] - 0.05)
    fig.tight_layout()
    save(fig, "speed_fairness.png")


# ── Figure 8: paired difference bar chart (main city, all methods) ───────────

def fig_paired_diff():
    # Data from new summary.md
    methods = [
        # (label, diff, ci, color, hatch)
        ("Nearest station",          +1.19, 0.18, C["nearest"],  ""),
        ("Return home",              +1.04, 0.15, C["home"],     ""),
        ("PPO, no station features", +0.70, 0.13, C["ppo_raw"],  "//"),
        ("DQN",                      +0.50, 0.11, C["dqn"],      ""),
        ("Multi-agent PPO",          +0.21, 0.14, C["ippo"],     "//"),
        ("PPO + fairness (w=0.3)",   +0.19, 0.10, C["ablation"], ".."),
        ("DQN + coverage reward",    +0.18, 0.10, C["dqn_cov"],  ""),
        ("PPO + fairness (w=1)",     +0.17, 0.11, C["ppo_fair"], "//"),
        ("PPO, entropy 0.003",       +0.17, 0.11, C["ablation"], ".."),
        ("PPO + coverage reward",    +0.07, 0.10, C["ppo_cov"],  ""),
        ("PPO (600k steps)",         +0.15, 0.10, C["ppo"],      ""),
        ("PPO (1.2M steps)",         +0.14, 0.11, C["ablation"], ".."),
        ("PPO + fairness (w=0.5)",   +0.15, 0.10, C["ablation"], ".."),
    ]
    # Sort by diff descending (worst at top)
    methods = sorted(methods, key=lambda x: -x[1])

    labels = [m[0] for m in methods]
    diffs  = np.array([m[1] for m in methods])
    cis    = np.array([m[2] for m in methods])
    colors = [m[3] for m in methods]

    fig, ax = plt.subplots(figsize=(7, 5))
    y = np.arange(len(labels))
    bars = ax.barh(y, diffs, xerr=cis, color=colors,
                   height=0.6, capsize=4, error_kw=dict(lw=1.2, capthick=1.2),
                   align="center")
    ax.axvline(0, color="black", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("mean response time vs max coverage (min)\n"
                  "positive = slower than max coverage, negative = faster")
    ax.set_title("Main city: paired difference versus max coverage\n"
                 "(bars = point estimate, whiskers = 95% CI over 100 test days)")

    # Shade CI-includes-zero region for reference
    for i, (d, ci) in enumerate(zip(diffs, cis)):
        if abs(d) <= ci:   # CI includes zero
            ax.get_children()  # just reference; mark with asterisk
            ax.text(d + ci + 0.01, i, "*", va="center", fontsize=9,
                    color="#555555")

    # Hatch ablations
    for bar, m in zip(bars, methods):
        if m[4]:
            bar.set_hatch(m[4])
            bar.set_edgecolor("#666666")

    # Legend for hatch
    core_patch   = mpatches.Patch(facecolor=C["ppo"],      label="Core methods")
    base_patch   = mpatches.Patch(facecolor=C["home"],     label="Baselines")
    ablat_patch  = mpatches.Patch(facecolor=C["ablation"], hatch="..",
                                  label="Ablations (hatched)")
    ax.legend(handles=[base_patch, core_patch, ablat_patch],
              fontsize=7, loc="lower right")
    ax.invert_yaxis()
    ax.set_xlim(-0.3, 1.5)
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
    print("3. Big city zone map (ppo_long15, 5 seeds)")
    fig_zones_big()
    print("4. Big city station-by-hour (ppo_long15 seed 0)")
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
