# Shifted conditions (main city, 100 test days)

Shifted zone: 15 (lowest planned demand). Each cell: city-wide mean response time / mean response time in the shifted zone (minutes). Learned methods are averaged over seeds.

| Method | normal | double_all_day | evening_event | Seeds |
|---|---|---|---|---|
| home | 9.28 / 8.59 | 9.39 / 7.98 | 9.39 / 9.00 | — |
| nearest | 9.41 / 10.38 | 9.65 / 10.48 | 9.53 / 10.72 | — |
| max_coverage | 8.22 / 10.84 | 8.54 / 11.34 | 8.39 / 11.18 | — |
| dqn_cov | 8.40 / 10.14 | 8.72 / 10.70 | 8.58 / 10.97 | 5 |
| dqn_plain | 8.71 / 10.40 | 9.02 / 10.70 | 8.88 / 10.99 | 5 |
| ippo_plain | 8.41 / 10.26 | 8.71 / 10.69 | 8.57 / 10.86 | 5 |
| ppo_cov | 8.28 / 10.68 | 8.57 / 11.21 | 8.46 / 11.16 | 5 |
| ppo_ent001 | 8.39 / 10.91 | 8.67 / 11.42 | 8.55 / 11.35 | 5 |
| ppo_ent003 | 8.38 / 10.76 | 8.65 / 11.18 | 8.57 / 11.24 | 5 |
| ppo_fair03 | 8.41 / 10.53 | 8.70 / 11.33 | 8.57 / 11.25 | 5 |
| ppo_fair05 | 8.36 / 10.57 | 8.68 / 11.11 | 8.54 / 11.17 | 5 |
| ppo_fair2 | 8.60 / 7.99 | 8.77 / 8.33 | 8.71 / 8.69 | 5 |
| ppo_fair | 8.39 / 10.12 | 8.70 / 10.57 | 8.55 / 10.69 | 5 |
| ppo_long12 | 8.36 / 10.61 | 8.68 / 11.23 | 8.54 / 11.29 | 5 |
| ppo_plain | 8.37 / 10.63 | 8.65 / 11.14 | 8.53 / 11.15 | 5 |
| ppo_raw | 8.91 / 11.37 | 9.24 / 11.98 | 9.11 / 12.17 | 5 |
