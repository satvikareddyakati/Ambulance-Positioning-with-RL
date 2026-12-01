# Results

Test set: the same 100 simulated days for every method. Learned methods: mean ± 95% CI over training seeds. *Slowest zone* = mean response time in the worst-served zone. *Zone gap* = slowest zone mean − fastest zone mean. *vs max coverage* = paired per-day difference in mean response time (negative = faster than max coverage), ± 95% CI over the 100 days.

## tiny city

| Method | Mean (min) | p90 (min) | ≤ 8 min (%) | Slowest zone (min) | Zone gap (min) | vs max coverage (min) | Seeds |
|---|---|---|---|---|---|---|---|
| Return home | 12.05 | 27.03 | 52.5 | 12.30 | 1.50 | +1.66 ± 0.13 | — |
| Nearest station | 10.90 | 25.04 | 64.2 | 11.29 | 0.48 | +0.52 ± 0.09 | — |
| Max coverage | 10.38 | 24.95 | 69.2 | 11.53 | 1.39 | — | — |
| Tabular Q | 10.25 ± 0.02 | 24.92 | 70.5 | 11.80 | 1.86 | -0.12 ± 0.07 | 5 |
| DQN | 10.31 ± 0.02 | 24.87 | 70.1 | 11.76 | 1.75 | -0.07 ± 0.06 | 5 |
| PPO | 10.33 ± 0.03 | 24.89 | 68.3 | 13.00 | 3.21 | -0.04 ± 0.11 | 5 |

## main city

| Method | Mean (min) | p90 (min) | ≤ 8 min (%) | Slowest zone (min) | Zone gap (min) | vs max coverage (min) | Seeds |
|---|---|---|---|---|---|---|---|
| Return home | 9.28 | 17.00 | 51.6 | 10.87 | 3.88 | +1.04 ± 0.15 | — |
| Nearest station | 9.41 | 17.00 | 51.2 | 10.40 | 2.01 | +1.19 ± 0.18 | — |
| Max coverage | 8.22 | 15.00 | 61.8 | 12.54 | 5.69 | — | — |
| DQN | 8.71 ± 0.05 | 15.80 | 56.8 | 12.14 | 4.66 | +0.50 ± 0.11 | 5 |
| PPO | 8.37 ± 0.02 | 15.00 | 59.8 | 12.59 | 5.71 | +0.15 ± 0.10 | 5 |
| DQN + coverage reward | 8.40 ± 0.01 | 15.00 | 59.5 | 12.66 | 5.76 | +0.18 ± 0.10 | 5 |
| PPO + coverage reward | 8.28 ± 0.07 | 15.00 | 61.1 | 12.93 | 6.03 | +0.07 ± 0.10 | 5 |
| PPO, raw observation (no station features) | 8.91 ± 0.03 | 16.00 | 54.4 | 13.17 | 6.16 | +0.70 ± 0.13 | 5 |
| PPO + fairness reward (time only) | 8.39 ± 0.07 | 15.00 | 60.0 | 12.89 | 5.97 | +0.17 ± 0.11 | 5 |
| PPO + fairness reward (time and late penalty) | 8.60 ± 0.05 | 15.71 | 57.8 | 12.53 | 5.78 | +0.38 ± 0.10 | 5 |
| Multi-agent PPO (one network per ambulance) | 8.41 ± 0.08 | 15.00 | 59.3 | 12.38 | 5.78 | +0.21 ± 0.14 | 5 |
| PPO, 1.2M steps | 8.36 ± 0.03 | 15.00 | 60.3 | 12.53 | 5.49 | +0.14 ± 0.11 | 5 |
| PPO, entropy 0.003 | 8.38 ± 0.06 | 15.00 | 60.0 | 12.36 | 5.36 | +0.17 ± 0.11 | 5 |
| PPO + fairness reward (w=0.3) | 8.41 ± 0.06 | 15.00 | 59.2 | 12.38 | 5.43 | +0.19 ± 0.10 | 5 |
| PPO + fairness reward (w=0.5) | 8.36 ± 0.03 | 15.00 | 59.7 | 12.52 | 5.48 | +0.15 ± 0.10 | 5 |

Best learned method on main: **PPO + coverage reward** (figures use seed 0).

## big city

| Method | Mean (min) | p90 (min) | ≤ 8 min (%) | Slowest zone (min) | Zone gap (min) | vs max coverage (min) | Seeds |
|---|---|---|---|---|---|---|---|
| Return home | 10.54 | 19.00 | 41.6 | 14.22 | 6.29 | +0.33 ± 0.16 | — |
| Nearest station | 11.42 | 21.00 | 37.6 | 14.75 | 4.54 | +1.20 ± 0.16 | — |
| Max coverage | 10.20 | 19.00 | 45.9 | 17.39 | 9.95 | — | — |
| PPO | 12.35 ± 0.26 | 22.36 | 33.0 | 20.93 | 12.50 | +2.16 ± 0.10 | 3 |
| PPO, occupied stations masked | 10.48 ± 0.04 | 19.00 | 43.8 | 16.90 | 8.55 | +0.29 ± 0.10 | 3 |
| PPO, 1.5M steps | 11.74 ± 0.06 | 21.15 | 35.9 | 19.01 | 10.01 | +1.55 ± 0.11 | 5 |

Best learned method on big: **PPO, occupied stations masked** (figures use seed 0).

