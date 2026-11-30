"""Response-time metrics for single days and for sets of days."""
from __future__ import annotations

import numpy as np


def _stats(rts: np.ndarray, zones: np.ndarray, n_zones: int, threshold: float) -> dict:
    if len(rts) == 0:
        return {"n_calls": 0, "mean": np.nan, "p90": np.nan, "pct_within": np.nan,
                "zone_mean": [np.nan] * n_zones}
    zone_mean = [float(rts[zones == z].mean()) if np.any(zones == z) else np.nan
                 for z in range(n_zones)]
    return {
        "n_calls": int(len(rts)),
        "mean": float(rts.mean()),
        "p90": float(np.percentile(rts, 90)),
        "pct_within": float(100.0 * np.mean(rts <= threshold)),
        "zone_mean": zone_mean,
    }


def summarize_day(sim) -> dict:
    rts = np.array([c.response_time for c in sim.calls], dtype=float)
    zones = np.array([c.zone for c in sim.calls], dtype=int)
    out = _stats(rts, zones, sim.cfg.n_zones, sim.cfg.threshold)
    out["response_times"] = rts
    out["zones"] = zones
    return out


def aggregate_days(days: list[dict], n_zones: int, threshold: float) -> dict:
    """Pool every call over all days, plus a 95% CI of the per-day mean."""
    rts = np.concatenate([d["response_times"] for d in days])
    zones = np.concatenate([d["zones"] for d in days])
    out = _stats(rts, zones, n_zones, threshold)
    day_means = np.array([d["mean"] for d in days if d["n_calls"] > 0])
    out["day_mean_ci95"] = float(1.96 * day_means.std(ddof=1) / np.sqrt(len(day_means)))
    out["n_days"] = len(days)
    out["day_means"] = [float(d["mean"]) for d in days]
    return out


def paired_difference(a: dict, b: dict) -> tuple[float, float]:
    """Mean and 95% CI of (a - b) per-day mean response time, over the same test days.

    Because every method sees exactly the same calls on a given day, comparing day by
    day removes most of the day-to-day noise and gives much tighter error bars.
    """
    diff = np.array(a["day_means"]) - np.array(b["day_means"])
    diff = diff[~np.isnan(diff)]
    return float(diff.mean()), float(1.96 * diff.std(ddof=1) / np.sqrt(len(diff)))
