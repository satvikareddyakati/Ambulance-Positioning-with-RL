"""Fixed-rule positioning policies.

Every policy has the signature policy(obs, sim) -> station index, and is called
only when sim.pending is the ambulance that needs a station.
"""
from __future__ import annotations

import numpy as np


def home_station(obs, sim) -> int:
    """Go back to the ambulance's own home station (what most real systems do)."""
    return sim.ambulances[sim.pending].home


def nearest_station(obs, sim) -> int:
    """Go to the station closest to where the call finished."""
    pos = np.asarray(sim.ambulances[sim.pending].position(sim.t))
    return int(np.argmin(np.abs(sim.cfg.station_xy - pos).sum(axis=1)))


def max_coverage(obs, sim) -> int:
    """Greedy maximal-covering rule, after Church & ReVelle (1974).

    Pick the station that adds the most *currently uncovered* expected demand
    (this hour's rates), where covered means some other available ambulance can
    reach the cell within the threshold. Ties (including "adds nothing") go to
    the closest station.
    """
    cfg = sim.cfg
    amb = sim.ambulances[sim.pending]
    uncovered = ~sim.covered_mask(exclude=amb.id)
    w = cfg.cell_rates[:, sim.hour]
    gains = np.array([
        w[uncovered & (cfg.response_times_from(s, sim.t) <= cfg.threshold)].sum()
        for s in cfg.station_xy
    ])
    dist = np.abs(cfg.station_xy - np.asarray(amb.position(sim.t))).sum(axis=1)
    return int(np.lexsort((dist, -np.round(gains, 9)))[0])


BASELINES = {
    "home": home_station,
    "nearest": nearest_station,
    "max_coverage": max_coverage,
}
