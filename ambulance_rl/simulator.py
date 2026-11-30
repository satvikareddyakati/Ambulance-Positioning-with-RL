"""Event-driven EMS simulator.

The simulator knows nothing about RL. It runs events until an ambulance finishes
a call with no queued calls waiting (a *decision point*), then stops and waits
for apply_action(station). Dispatching is always closest-available-ambulance.

All randomness for a day (call times, locations, service times) is drawn in
reset(), so the same seed gives the same calls no matter which policy runs.
This "common random numbers" setup makes policy comparisons much less noisy.
"""
from __future__ import annotations

import heapq
from collections import deque
from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from .config import CityConfig


class Status(IntEnum):
    IDLE = 0        # stopped: at a station, or awaiting a positioning decision
    TO_STATION = 1  # driving to a station (can be dispatched on the way)
    TO_CALL = 2     # driving to a patient
    BUSY = 3        # on scene / transporting / handing over


class Event(IntEnum):
    CALL = 0
    ARRIVE_SCENE = 1
    SERVICE_DONE = 2
    ARRIVE_STATION = 3


@dataclass
class Call:
    id: int
    time: float
    cell: tuple
    zone: int
    service_time: float
    ambulance: int | None = None
    response_time: float | None = None


def point_on_path(origin, dest, frac: float):
    """Position after covering `frac` of an L-shaped path (rows first, then columns)."""
    dr, dc = dest[0] - origin[0], dest[1] - origin[1]
    total = abs(dr) + abs(dc)
    if total == 0:
        return tuple(dest)
    d = min(max(frac, 0.0), 1.0) * total
    if d <= abs(dr):
        return (origin[0] + np.sign(dr) * d, origin[1])
    return (dest[0], origin[1] + np.sign(dc) * (d - abs(dr)))


@dataclass
class Ambulance:
    id: int
    home: int
    status: Status
    origin: tuple
    dest: tuple
    depart_t: float = 0.0
    arrive_t: float = 0.0
    station: int | None = None   # station it is at or driving to
    call: int | None = None
    busy_since: float = 0.0
    version: int = 0             # bumped on every new order; stale events are ignored

    def position(self, t: float):
        if self.status in (Status.IDLE, Status.BUSY) or t >= self.arrive_t:
            return tuple(self.dest)
        if t <= self.depart_t:
            return tuple(self.origin)
        frac = (t - self.depart_t) / (self.arrive_t - self.depart_t)
        return point_on_path(self.origin, self.dest, frac)

    @property
    def available(self) -> bool:
        return self.status in (Status.IDLE, Status.TO_STATION)


class Simulator:
    def __init__(self, cfg: CityConfig):
        self.cfg = cfg
        self.calls: list[Call] = []
        self.done = True

    # ------------------------------------------------------------------ setup
    def reset(self, seed: int) -> None:
        cfg = self.cfg
        rng = np.random.default_rng(seed)
        self.calls = self._generate_calls(rng)
        self.call_times = np.array([c.time for c in self.calls])
        self.call_zones = np.array([c.zone for c in self.calls], dtype=int)

        self.t = 0.0
        self._heap: list = []
        self._seq = 0
        self.ambulances = []
        for i, home in enumerate(cfg.home_stations):
            xy = tuple(cfg.station_xy[home])
            self.ambulances.append(Ambulance(i, home, Status.IDLE, xy, xy, station=home))
        for c in self.calls:
            self._push(c.time, Event.CALL, c.id)

        self.queue: deque = deque()   # calls waiting because no ambulance was available
        self.pending: int | None = None
        self.n_arrived = 0            # calls that have come in so far
        self.reached: list[int] = []  # call ids, in the order an ambulance reached them
        self.n_en_route_dispatches = 0  # calls taken by an ambulance still driving to a station
        self.done = len(self.calls) == 0

    def _generate_calls(self, rng) -> list[Call]:
        cfg = self.cfg
        raw = []
        for h in range(24):
            for z in range(cfg.n_zones):
                n = rng.poisson(cfg.call_rates[z, h])
                if n == 0:
                    continue
                times = (h + rng.random(n)) * 60.0
                cells = rng.choice(cfg.cells_by_zone[z], size=n)
                services = rng.lognormal(cfg.service_mu, cfg.service_sigma, size=n)
                raw.extend(zip(times, cells, [z] * n, services))
        raw.sort(key=lambda x: x[0])
        return [Call(i, float(t), tuple(cfg.cells[c]), int(z), float(s))
                for i, (t, c, z, s) in enumerate(raw)]

    def _push(self, t, kind, a, b=0):
        heapq.heappush(self._heap, (t, self._seq, kind, a, b))
        self._seq += 1

    # ------------------------------------------------------------ main loop
    def run_until_decision(self) -> int | None:
        """Process events until an ambulance needs a station, or the day is over.

        Returns the id of the ambulance awaiting a decision, or None when every
        call of the day has been reached (the episode is over).
        """
        while self.pending is None:
            if len(self.reached) == len(self.calls):
                self.done = True
                return None
            t, _, kind, a, b = heapq.heappop(self._heap)
            self.t = t
            if kind == Event.CALL:
                self._on_call(self.calls[a])
                continue
            amb = self.ambulances[a]
            if b != amb.version:
                continue   # this event belonged to an order that was replaced
            if kind == Event.ARRIVE_SCENE:
                self._on_arrive_scene(amb)
            elif kind == Event.SERVICE_DONE:
                self._on_service_done(amb)
            else:
                amb.status = Status.IDLE
        return self.pending

    def apply_action(self, station: int) -> None:
        """Send the ambulance awaiting a decision to `station`."""
        if self.pending is None:
            raise RuntimeError("no ambulance is waiting for a decision")
        if not 0 <= station < self.cfg.n_stations:
            raise ValueError(f"invalid station {station}")
        amb = self.ambulances[self.pending]
        self.pending = None
        pos = amb.position(self.t)
        target = tuple(self.cfg.station_xy[station])
        travel = self.cfg.travel_time(pos, target, self.t)
        amb.version += 1
        amb.station = station
        amb.origin, amb.dest = pos, target
        amb.depart_t, amb.arrive_t = self.t, self.t + travel
        if travel <= 0:
            amb.status = Status.IDLE
        else:
            amb.status = Status.TO_STATION
            self._push(amb.arrive_t, Event.ARRIVE_STATION, amb.id, amb.version)

    # -------------------------------------------------------------- events
    def _on_call(self, call: Call) -> None:
        self.n_arrived += 1
        amb = self._closest_available(call.cell)
        if amb is None:
            self.queue.append(call.id)
        else:
            if amb.status == Status.TO_STATION:
                self.n_en_route_dispatches += 1
            self._dispatch(amb, call)

    def _closest_available(self, cell):
        best, best_tt = None, np.inf
        for amb in self.ambulances:
            if amb.available:
                tt = self.cfg.travel_time(amb.position(self.t), cell, self.t)
                if tt < best_tt - 1e-9:
                    best, best_tt = amb, tt
        return best

    def _dispatch(self, amb: Ambulance, call: Call) -> None:
        pos = amb.position(self.t)
        travel = self.cfg.travel_time(pos, call.cell, self.t)
        amb.version += 1
        amb.status = Status.TO_CALL
        amb.origin, amb.dest = pos, call.cell
        amb.depart_t = self.t + self.cfg.dispatch_delay
        amb.arrive_t = amb.depart_t + travel
        amb.station, amb.call = None, call.id
        call.ambulance = amb.id
        self._push(amb.arrive_t, Event.ARRIVE_SCENE, amb.id, amb.version)

    def _on_arrive_scene(self, amb: Ambulance) -> None:
        call = self.calls[amb.call]
        call.response_time = self.t - call.time
        self.reached.append(call.id)
        amb.status = Status.BUSY
        amb.origin = amb.dest
        amb.busy_since = self.t
        # Simplification: the ambulance becomes free where the patient was
        # (no separate hospital location; transport time is part of service time).
        self._push(self.t + call.service_time, Event.SERVICE_DONE, amb.id, amb.version)

    def _on_service_done(self, amb: Ambulance) -> None:
        amb.call = None
        if self.queue:
            self._dispatch(amb, self.calls[self.queue.popleft()])
        else:
            amb.status = Status.IDLE
            amb.station = None
            self.pending = amb.id

    # ---------------------------------------------------- state summaries
    @property
    def hour(self) -> int:
        return int(self.t // 60) % 24

    def time_until_free(self, amb: Ambulance) -> float:
        """A dispatcher's estimate (uses the mean service time, not the true one)."""
        if amb.status == Status.BUSY:
            return max(0.0, self.cfg.service_mean - (self.t - amb.busy_since))
        if amb.status == Status.TO_CALL:
            return max(0.0, amb.arrive_t - self.t) + self.cfg.service_mean
        return 0.0

    def recent_call_counts(self, window: float = 60.0) -> np.ndarray:
        times = self.call_times[: self.n_arrived]
        lo = np.searchsorted(times, self.t - window, side="right")
        return np.bincount(self.call_zones[lo: self.n_arrived], minlength=self.cfg.n_zones)

    def covered_mask(self, exclude: int | None = None) -> np.ndarray:
        """Cells that some available ambulance can reach within the threshold.

        An ambulance driving to a station counts as being at that station.
        """
        mask = np.zeros(len(self.cfg.cells), dtype=bool)
        for amb in self.ambulances:
            if amb.available and amb.id != exclude:
                mask |= self.cfg.response_times_from(amb.dest, self.t) <= self.cfg.threshold
        return mask

    def station_features(self) -> np.ndarray:
        """(n_stations, 4) features for the ambulance awaiting a decision.

        Columns: travel time there (/30 min); share of this hour's demand that the station
        would newly cover; the same for next hour's demand; available ambulances already
        at / heading to the station (/ n_ambulances). Inspired by the coverage-based basis
        functions of Maxwell et al. (2010). Zeros if no ambulance is waiting.
        """
        cfg = self.cfg
        out = np.zeros((cfg.n_stations, 4))
        if self.pending is None:
            return out
        amb = self.ambulances[self.pending]
        pos = np.asarray(amb.position(self.t))
        out[:, 0] = np.abs(cfg.station_xy - pos).sum(axis=1) / cfg.speed \
            * cfg.travel_factor(self.t) / 30.0
        uncovered = ~self.covered_mask(exclude=amb.id)
        cover = cfg.station_cover(self.t)
        for col, hour in ((1, self.hour), (2, (self.hour + 1) % 24)):
            w = cfg.cell_rates[:, hour]
            if w.sum() > 0:
                out[:, col] = (cover & uncovered) @ w / w.sum()
        for o in self.ambulances:
            if o.available and o.id != amb.id and o.station is not None:
                out[o.station, 3] += 1.0 / cfg.n_ambulances
        return out

    def action_mask(self) -> np.ndarray:
        """(n_stations,) bool: stations the waiting ambulance may be sent to.

        With cfg.mask_occupied, stations that another available ambulance is at or
        driving to are ruled out (max coverage never picks one: they add no coverage).
        All True otherwise, or if that would rule out every station.
        """
        mask = np.ones(self.cfg.n_stations, dtype=bool)
        if self.cfg.mask_occupied and self.pending is not None:
            for o in self.ambulances:
                if o.available and o.id != self.pending and o.station is not None:
                    mask[o.station] = False
            if not mask.any():
                mask[:] = True
        return mask

    def coverage(self, exclude: int | None = None) -> float:
        """Share of this hour's expected demand that is covered."""
        w = self.cfg.cell_rates[:, self.hour]
        total = w.sum()
        if total == 0:
            return 1.0
        return float(w[self.covered_mask(exclude)].sum() / total)
