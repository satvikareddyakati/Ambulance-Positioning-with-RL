"""Turn the NYC EMS Incident Dispatch Data CSV into simulator parameters.

1. Download the CSV from https://data.cityofnewyork.us/d/76xm-jjuj (Export -> CSV).
   The full file is several GB; filtering to one year on the website first is fine.
2. python scripts/process_nyc.py path/to/EMS_Incident_Dispatch_Data.csv
3. Use it:  python scripts/run_baselines.py --config nyc

Writes data/nyc_params.json with:
  - zone_shares (16 x 24): each zone's share of all calls, by hour of day
  - service time: lognormal fit of (INCIDENT_CLOSE_DATETIME - FIRST_ON_SCENE_DATETIME)
  - summary statistics of the real travel and response times, for the report

How ZIP codes become zones: incident locations are only given at ZIP-code level, and our
city is a grid, not a map. ZIP codes are sorted by call volume and split into 16 groups,
so the spread of busy and quiet zones (and each group's own daily pattern) comes from the
data. Which group goes in which grid zone is a fixed random shuffle (seed 0), so the
geography itself is synthetic. Say this in the report.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

COLS = {
    "time": "INCIDENT_DATETIME",
    "zip": "ZIPCODE",
    "on_scene": "FIRST_ON_SCENE_DATETIME",
    "close": "INCIDENT_CLOSE_DATETIME",
    "travel": "INCIDENT_TRAVEL_TM_SECONDS_QY",
    "response": "INCIDENT_RESPONSE_SECONDS_QY",
}
N_ZONES = 16


def parse_dates(s: pd.Series) -> pd.Series:
    out = pd.to_datetime(s, format="%m/%d/%Y %I:%M:%S %p", errors="coerce")
    if out.notna().mean() < 0.5:          # some exports use ISO timestamps instead
        out = pd.to_datetime(s, format="mixed", errors="coerce")
    return out


def load(path: str, chunksize: int = 500_000, max_rows: int | None = None) -> pd.DataFrame:
    header = pd.read_csv(path, nrows=0).columns
    missing = [c for k, c in COLS.items() if c not in header and k != "response"]
    if missing:
        sys.exit(f"Missing columns {missing}.\nColumns in the file: {list(header)}\n"
                 "Edit COLS at the top of this script to match.")
    use = [c for c in COLS.values() if c in header]
    parts, n = [], 0
    for chunk in pd.read_csv(path, usecols=use, chunksize=chunksize, dtype=str):
        df = pd.DataFrame({
            "time": parse_dates(chunk[COLS["time"]]),
            "zip": chunk[COLS["zip"]].str.strip().str[:5],
            "on_scene": parse_dates(chunk[COLS["on_scene"]]),
            "close": parse_dates(chunk[COLS["close"]]),
            "travel": pd.to_numeric(chunk[COLS["travel"]], errors="coerce"),
        })
        if COLS["response"] in chunk:
            df["response"] = pd.to_numeric(chunk[COLS["response"]], errors="coerce")
        parts.append(df)
        n += len(chunk)
        print(f"  read {n:,} rows", flush=True)
        if max_rows and n >= max_rows:
            break
    return pd.concat(parts, ignore_index=True)


def fit(df: pd.DataFrame) -> dict:
    df = df.dropna(subset=["time"])
    df = df[df["zip"].str.fullmatch(r"\d{5}", na=False)]
    n_days = max(df["time"].dt.normalize().nunique(), 1)

    # Calls per ZIP -> 16 groups of ZIPs from busiest to quietest.
    counts = df["zip"].value_counts()
    groups = np.array_split(counts.index.to_numpy(), N_ZONES)
    zip_to_group = {z: g for g, zs in enumerate(groups) for z in zs}
    order = np.random.default_rng(0).permutation(N_ZONES)    # group -> grid zone
    df = df.assign(zone=df["zip"].map(zip_to_group).map(lambda g: int(order[g])),
                   hour=df["time"].dt.hour)
    table = pd.crosstab(df["zone"], df["hour"]).reindex(
        index=range(N_ZONES), columns=range(24), fill_value=0).to_numpy(float)
    shares = table / table.sum()

    # Busy time after reaching the patient: on scene -> incident closed.
    busy = (df["close"] - df["on_scene"]).dt.total_seconds() / 60
    busy = busy[(busy >= 5) & (busy <= 240)]          # drop obvious data errors
    log_b = np.log(busy.to_numpy())
    mu, sigma = float(log_b.mean()), float(log_b.std())
    mean = float(np.exp(mu + sigma ** 2 / 2))
    cv = float(np.sqrt(np.exp(sigma ** 2) - 1))

    travel = df["travel"].dropna() / 60
    travel = travel[(travel > 0) & (travel < 120)]
    out = {
        "n_incidents": int(len(df)),
        "n_days": int(n_days),
        "calls_per_hour_citywide": float(len(df) / n_days / 24),
        "zone_shares": shares.tolist(),
        "zone_order_seed": 0,
        "zips_per_zone": [len(g) for g in groups],
        "service_lognormal": {"mean": mean, "cv": cv, "mu": mu, "sigma": sigma,
                              "median": float(busy.median()), "n": int(len(busy))},
        "travel_minutes": {"median": float(travel.median()), "p90": float(travel.quantile(0.9))},
        "hourly_profile": (table.sum(axis=0) / table.sum()).tolist(),
    }
    if "response" in df:
        resp = df["response"].dropna() / 60
        resp = resp[(resp > 0) & (resp < 120)]
        out["response_minutes"] = {"median": float(resp.median()), "mean": float(resp.mean()),
                                   "p90": float(resp.quantile(0.9))}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv")
    p.add_argument("--out", default="data/nyc_params.json")
    p.add_argument("--max-rows", type=int, default=None, help="read only this many rows")
    args = p.parse_args()
    params = fit(load(args.csv, max_rows=args.max_rows))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(params, f, indent=1)
    s = params["service_lognormal"]
    print(f"\n{params['n_incidents']:,} incidents over {params['n_days']} days "
          f"({params['calls_per_hour_citywide']:.0f} calls/hour city-wide)")
    print(f"service time: mean {s['mean']:.1f} min, CV {s['cv']:.2f}, median {s['median']:.1f}")
    print(f"real travel time: median {params['travel_minutes']['median']:.1f} min")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
