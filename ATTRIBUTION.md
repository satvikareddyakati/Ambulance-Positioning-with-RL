# Attribution

## AI and Code Assistance

The project idea, problem formulation, and proposal are the team's own work.
All code in this repository was written with the assistance of Claude (Anthropic),
with the course instructor's permission, and reviewed and tested by the team.

## Third-Party Libraries

- **PyTorch** — neural-network training
- **Gymnasium** — environment interface
- **Stable-Baselines3** — used only in `scripts/sb3_check.py` to validate our PPO implementation; no SB3 code appears in the main codebase
- **NumPy** — numerical computations
- **Matplotlib** — figures
- **pandas** — reading the NYC EMS CSV in `scripts/process_nyc.py`

## Data

The NYC EMS dataset (NYC Open Data, [76xm-jjuj](https://data.cityofnewyork.us/d/76xm-jjuj))
is public.
We provide `scripts/process_nyc.py`, which fits demand-shape and service-time parameters
from the CSV into a `nyc` city configuration.
That configuration was not used in the reported experiments.
Fitting all simulator parameters to real data is future work.
