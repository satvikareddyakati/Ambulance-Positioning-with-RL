"""City configurations for the ambulance positioning simulator.

Units: distances are in grid cells (1 cell is roughly 1 km), times are in minutes.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _split_bins(n: int, k: int) -> np.ndarray:
    """Map each index 0..n-1 to one of k near-equal contiguous bins."""
    bins = np.empty(n, dtype=int)
    for b, idx in enumerate(np.array_split(np.arange(n), k)):
        bins[idx] = b
    return bins


def _circular_hour_gap(hours: np.ndarray, peak: float) -> np.ndarray:
    d = np.abs(hours - peak) % 24
    return np.minimum(d, 24 - d)


@dataclass
class CityConfig:
    name: str
    grid_size: int
    stations: list                      # (row, col) of each station
    home_stations: list                 # station index of each ambulance's home
    zone_rows: int                      # the grid is split into zone_rows x zone_cols zones
    zone_cols: int
    hourly_rates: np.ndarray            # (n_zones, 24): expected calls per hour, per zone
    speed: float = 0.5                  # cells per minute (~30 km/h)
    dispatch_delay: float = 1.0         # minutes from call arrival until the ambulance departs
    rush_hours: tuple = ((7, 9), (16, 19))  # [start, end) hours where travel is slower
    rush_factor: float = 1.5
    service_mean: float = 35.0          # minutes busy after reaching the patient (lognormal)
    service_cv: float = 0.5             # coefficient of variation of service time
    threshold: float = 8.0              # response-time target (minutes)
    late_penalty: float = 10.0          # extra penalty per call slower than threshold
    coverage_weight: float = 0.0        # weight of the coverage reward term (0 = off)
    reward_scale: float = 1.0           # multiplies the whole reward (useful for neural nets)
    station_features: bool = True       # add per-station coverage features to the observation
    fairness_weight: float = 0.0        # 0 = every call counts the same; 1 = every zone counts the same
    fair_late_penalty: bool = True      # fairness weights also apply to the late penalty (False = v1: time only)
    mask_occupied: bool = False         # learners may not pick a station another available ambulance holds
    shift: tuple | None = None          # (zone, start_hour, end_hour, multiplier): unexpected demand change

    def __post_init__(self):
        g = self.grid_size
        self.stations = [tuple(int(v) for v in s) for s in self.stations]
        self.hourly_rates = np.asarray(self.hourly_rates, dtype=float)
        if self.hourly_rates.shape != (self.n_zones, 24):
            raise ValueError(f"hourly_rates must have shape ({self.n_zones}, 24)")
        if np.any(self.hourly_rates < 0):
            raise ValueError("hourly_rates must be non-negative")
        for r, c in self.stations:
            if not (0 <= r < g and 0 <= c < g):
                raise ValueError(f"station {(r, c)} is outside the grid")
        for h in self.home_stations:
            if not 0 <= h < self.n_stations:
                raise ValueError(f"home station {h} does not exist")

        rows, cols = _split_bins(g, self.zone_rows), _split_bins(g, self.zone_cols)
        self.zone_of_cell = rows[:, None] * self.zone_cols + cols[None, :]   # (g, g)
        self.cells = np.array([(r, c) for r in range(g) for c in range(g)], dtype=float)
        self.cell_zone = self.zone_of_cell.reshape(-1)                        # row-major
        self.cells_by_zone = [np.flatnonzero(self.cell_zone == z) for z in range(self.n_zones)]
        self.station_xy = np.array(self.stations, dtype=float)

        sigma2 = np.log(1.0 + self.service_cv ** 2)
        self.service_sigma = float(np.sqrt(sigma2))
        self.service_mu = float(np.log(self.service_mean) - sigma2 / 2)

        # Calls are generated from call_rates. Policies and features only see hourly_rates
        # (the planned demand), so a `shift` is a surprise to every method.
        self.call_rates = self.hourly_rates.copy()
        if self.shift is not None:
            z, h0, h1, mult = self.shift
            self.call_rates[int(z), int(h0):int(h1)] *= mult

        # Per-zone weight that makes the summed reward equal "every zone counts the same":
        # weight_z = (1 / n_zones) / (zone's share of calls). Average weight per call is 1.
        share = self.hourly_rates.sum(axis=1) / max(self.hourly_rates.sum(), 1e-12)
        self.zone_fair_weight = np.where(share > 0, 1.0 / (self.n_zones * np.maximum(share, 1e-12)), 0.0)

        # Demand rate of each cell per hour, assuming calls are uniform within a zone.
        zone_sizes = np.array([len(c) for c in self.cells_by_zone], dtype=float)
        self.cell_rates = self.hourly_rates[self.cell_zone] / zone_sizes[self.cell_zone][:, None]

    @property
    def n_ambulances(self) -> int:
        return len(self.home_stations)

    @property
    def n_stations(self) -> int:
        return len(self.stations)

    @property
    def n_zones(self) -> int:
        return self.zone_rows * self.zone_cols

    def travel_factor(self, t: float) -> float:
        hour = int(t // 60) % 24
        return self.rush_factor if any(s <= hour < e for s, e in self.rush_hours) else 1.0

    def travel_time(self, a, b, t: float) -> float:
        """Driving time from a to b (Manhattan distance), using traffic at time t."""
        dist = abs(a[0] - b[0]) + abs(a[1] - b[1])
        return dist / self.speed * self.travel_factor(t)

    def station_cover(self, t: float) -> np.ndarray:
        """(n_stations, n_cells) bool: cells within the threshold of each station at time t."""
        f = self.travel_factor(t)
        cache = self.__dict__.setdefault("_cover_cache", {})
        if f not in cache:
            cache[f] = np.stack([self.response_times_from(s, t) <= self.threshold
                                 for s in self.station_xy])
        return cache[f]

    def response_times_from(self, origin, t: float) -> np.ndarray:
        """Dispatch delay + travel time from origin to every cell (flat, row-major)."""
        dist = np.abs(self.cells - np.asarray(origin, dtype=float)).sum(axis=1)
        return self.dispatch_delay + dist / self.speed * self.travel_factor(t)


def tiny_config(**overrides) -> CityConfig:
    """5x5 grid, 3 stations, 2 ambulances. The east side gets 5x more calls.

    Rates do not change with the hour and there is no rush hour, so the tabular
    agent does not need time of day in its state.
    """
    rates = np.zeros((2, 24))
    rates[0, :] = 0.2   # west zone (columns 0-2), calls per hour
    rates[1, :] = 1.0   # east zone (columns 3-4)
    kw = dict(
        name="tiny", grid_size=5,
        stations=[(2, 0), (2, 2), (2, 4)],   # west, centre, east
        home_stations=[0, 1],                # homes are west and centre: the "wrong" side
        zone_rows=1, zone_cols=2,
        hourly_rates=rates, rush_hours=(),
    )
    kw.update(overrides)
    return CityConfig(**kw)


def _two_hotspot_rates(g, zr, zc, downtown, residential, spread, calls_per_hour):
    """Synthetic demand: a daytime 'downtown' and an evening 'residential' hotspot."""
    rows, cols = _split_bins(g, zr), _split_bins(g, zc)
    zone_of_cell = rows[:, None] * zc + cols[None, :]
    centers = np.array([np.argwhere(zone_of_cell == z).mean(axis=0) for z in range(zr * zc)])
    hours = np.arange(24)
    prof_down = 0.3 + np.exp(-(_circular_hour_gap(hours, 13) / 4.0) ** 2)
    prof_res = 0.3 + np.exp(-(_circular_hour_gap(hours, 20) / 3.5) ** 2)
    w_down = np.exp(-np.sum((centers - downtown) ** 2, axis=1) / (2 * spread ** 2))
    w_res = np.exp(-np.sum((centers - residential) ** 2, axis=1) / (2 * spread ** 2))
    rates = 0.15 + 1.0 * w_down[:, None] * prof_down + 0.7 * w_res[:, None] * prof_res
    return rates * calls_per_hour * 24 / rates.sum()


def main_config(calls_per_hour: float = 2.0, **overrides) -> CityConfig:
    """10x10 grid, 8 stations, 16 zones, 5 ambulances, synthetic demand.

    Demand has a daytime 'downtown' hotspot and an evening 'residential' hotspot,
    so the best positions change during the day. 2.0 calls/hour keeps the load
    where positioning matters (at 3.3/hour most delay came from queueing).
    """
    kw = dict(
        name="main", grid_size=10,
        stations=[(1, 1), (1, 5), (1, 8), (4, 3), (5, 7), (8, 1), (8, 5), (8, 8)],
        home_stations=[0, 2, 3, 5, 7],
        zone_rows=4, zone_cols=4,
        hourly_rates=_two_hotspot_rates(10, 4, 4, [3, 6], [7, 2], 2.5, calls_per_hour),
    )
    kw.update(overrides)
    return CityConfig(**kw)


def big_config(calls_per_hour: float = 4.8, **overrides) -> CityConfig:
    """Stretch goal 1: 20x20 grid, 20 stations, 16 zones, 12 ambulances.

    Same demand shape as the main city, stretched to the bigger grid; calls per hour
    scaled with the number of ambulances (2.0 x 12 / 5) to keep a similar load.
    """
    stations = [(r, c) for r in (2, 6, 10, 13, 17) for c in (2, 7, 12, 17)]
    kw = dict(
        name="big", grid_size=20, stations=stations,
        home_stations=[0, 2, 3, 5, 6, 9, 10, 12, 14, 16, 17, 19],
        zone_rows=4, zone_cols=4,
        hourly_rates=_two_hotspot_rates(20, 4, 4, [6, 12], [14, 4], 5.0, calls_per_hour),
    )
    kw.update(overrides)
    return CityConfig(**kw)


def nyc_config(params_path: str = "data/nyc_params.json", calls_per_hour: float = 2.0,
               **overrides) -> CityConfig:
    """Main-city layout with demand pattern and service times fitted to NYC EMS data.

    Run scripts/process_nyc.py first. The real city has hundreds of calls per hour,
    so the *shape* of demand (which zones, which hours) comes from the data but the total
    is scaled to `calls_per_hour` to keep the load right for 5 ambulances.
    """
    import json
    import os
    if not os.path.exists(params_path):
        raise FileNotFoundError(f"{params_path} not found: run scripts/process_nyc.py first")
    with open(params_path) as f:
        params = json.load(f)
    shares = np.asarray(params["zone_shares"], dtype=float)
    svc = params["service_lognormal"]
    kw = dict(hourly_rates=shares * calls_per_hour * 24,
              service_mean=svc["mean"], service_cv=svc["cv"])
    kw.update(overrides)
    cfg = main_config(**kw)
    cfg.name = "nyc"
    return cfg


CONFIGS = {"tiny": tiny_config, "main": main_config, "big": big_config, "nyc": nyc_config}
