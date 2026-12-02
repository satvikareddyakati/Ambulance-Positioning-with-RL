# Smarter Ambulance Positioning with Reinforcement Learning

**Team:** Hasini Kavuru, Akati Satvika Reddy  
**Course:** CSCE 642 Deep Reinforcement Learning, Texas A&M University  
**Report:** The final report was submitted on Canvas.  
**Video:** [presentation/Ambulance_RL_Video.mp4](presentation/Ambulance_RL_Video.mp4) (4 min 17 s)

## Problem

When an ambulance finishes a call, the agent picks which station it should drive to and wait
at next. We model this as a semi-Markov decision process (decisions happen at irregular
intervals) and train three RL agents: tabular SMDP Q-learning, SMDP Double DQN, and SMDP
PPO with GAE. We compare them against three rule-based baselines on three synthetic grid
cities of increasing size.

## Quick start

```bash
pip install -r requirements.txt
pytest -q                                    # 23 sanity tests (~15 seconds)
python scripts/run_baselines.py --config main
sh scripts/run_all.sh                        # all experiments + analysis, ~4.5-5 h on one CPU
```

`run_all.sh` runs the core experiments first (~2.5-3 h, prints `CORE DONE`), then the
stretch goals (~2.5 h, adds fair v2, masked PPO, and extended ablations). It skips
finished runs, so it can be stopped and restarted.

**On Google Colab:** upload the folder, `pip install -r requirements.txt`, then
`!sh scripts/run_all.sh`. Download `results/` before the session ends.

Results go to `results/`: `summary.md` (all tables), `shift.md`, `sb3_check.json`,
`baselines_big.txt`, figures, and one JSON + model file per training run in `results/runs/`.

To regenerate report figures from existing results:
```bash
python scripts/make_report_figures.py
```

## Results

Mean response time in minutes on the 100 test days (seeds 0-99).
Learned methods: mean ± 95% CI over training seeds.

### Tiny city (5×5, 2 ambulances, 3 stations, 2 zones)

| Method | Mean (min) | ≤8 min (%) | vs max coverage (min) |
|---|---|---|---|
| Return home | 12.05 | 52.5 | +1.66 ± 0.13 |
| Nearest station | 10.90 | 64.2 | +0.52 ± 0.09 |
| Max coverage | 10.38 | 69.2 | — |
| Tabular Q (5 seeds) | **10.25 ± 0.02** | 70.5 | **−0.12 ± 0.07** |
| DQN (5 seeds) | 10.31 ± 0.02 | 70.1 | −0.07 ± 0.06 |
| PPO (5 seeds) | 10.33 ± 0.03 | 68.3 | −0.04 ± 0.11 |

### Main city (10×10, 5 ambulances, 8 stations, 16 zones)

| Method | Mean (min) | ≤8 min (%) | vs max coverage (min) |
|---|---|---|---|
| Return home | 9.28 | 51.6 | +1.04 ± 0.15 |
| Nearest station | 9.41 | 51.2 | +1.19 ± 0.18 |
| Max coverage | 8.22 | 61.8 | — |
| DQN | 8.71 ± 0.05 | 56.8 | +0.50 ± 0.11 |
| PPO | 8.37 ± 0.02 | 59.8 | +0.15 ± 0.10 |
| PPO + coverage reward | **8.28 ± 0.07** | 61.1 | **+0.07 ± 0.10** (tied) |
| PPO, raw observation | 8.91 ± 0.03 | 54.4 | +0.70 ± 0.13 |
| PPO fair v1, w=1 | 8.39 ± 0.07 | 60.0 | +0.17 ± 0.11 |
| PPO fair v2, w=1 | 8.60 ± 0.05 | 57.8 | +0.38 ± 0.10 |

Station features (travel time, demand coverage, idle count per station) were the
single biggest improvement: removing them raised mean response time from 8.37 to 8.91 min.

### Big city (20×20, 12 ambulances, 20 stations, 16 zones)

| Method | Mean (min) | ≤8 min (%) | vs max coverage (min) |
|---|---|---|---|
| Return home | 10.54 | 41.6 | +0.33 ± 0.16 |
| Nearest station | 11.42 | 37.6 | +1.20 ± 0.16 |
| Max coverage | 10.20 | 45.9 | — |
| PPO (3 seeds, 600k steps) | 12.35 ± 0.26 | 33.0 | +2.16 ± 0.10 |
| PPO (5 seeds, 1.5M steps) | **11.74 ± 0.06** | 35.9 | **+1.55 ± 0.11** |
| PPO, masked (5 seeds, 600k steps) | 10.49 ± 0.03 | 43.5 | +0.29 ± 0.10 |

## Repo layout

| File | What it does |
|---|---|
| `ambulance_rl/config.py` | `CityConfig`; tiny (5×5), main (10×10), big (20×20), and nyc cities |
| `ambulance_rl/simulator.py` | Event-driven EMS simulator, no RL code inside |
| `ambulance_rl/env.py` | Gymnasium environment (semi-MDP: one step per decision) |
| `ambulance_rl/baselines.py` | Return-home, nearest-station, greedy max-coverage |
| `ambulance_rl/tabular_q.py` | Tabular SMDP Q-learning |
| `ambulance_rl/dqn.py` | SMDP Double DQN (PyTorch) |
| `ambulance_rl/ppo.py` | SMDP PPO with GAE (PyTorch) |
| `ambulance_rl/ppo_multi.py` | Multi-agent PPO: one actor-critic per ambulance |
| `ambulance_rl/loading.py` | Load a trained run back into a policy |
| `ambulance_rl/deep_common.py` | Networks, seeding, training days, validation days |
| `ambulance_rl/metrics.py`, `evaluate.py` | Metrics, paired differences, test-day evaluation |
| `scripts/train_tabular.py` | Train tabular Q-learning |
| `scripts/train_deep.py` | Train DQN or PPO (single- or multi-agent) |
| `scripts/run_all.sh` | Full experiment set |
| `scripts/analyze.py` | Build tables and figures from results/ |
| `scripts/make_report_figures.py` | Generate figures for the report from results/ |
| `scripts/sb3_check.py` | Validate our PPO against Stable-Baselines3 |
| `scripts/eval_shift.py` | Test policies on shifted-demand scenarios |
| `scripts/eval_fairness_val.py` | Fairness weight selection on validation days |
| `scripts/process_nyc.py` | NYC EMS CSV → data/nyc_params.json |
| `tests/test_simulator.py` | 23 sanity tests |
| `presentation/Ambulance_RL_Presentation.pptx` | Presentation slides, with the talk script in the speaker notes |
| `presentation/Ambulance_RL_Video.mp4` | Recorded presentation video |

## Model

**Semi-MDP.** Decisions happen at irregular intervals (whenever an ambulance
becomes free after a call). The agent discounts by γ^τ with γ = 0.995 per minute.

**Simulator.** Priority queue of four event types: call arrives, ambulance reaches the
scene, service ends, ambulance reaches its station. The closest available ambulance is
dispatched; one still driving to a station can be rerouted. If none is free the call waits
in a FIFO queue. When service ends and the queue is empty: a decision point.

**Common random numbers.** A day's calls are drawn in `reset(seed)`, so every policy
faces identical calls on the same day and can be compared day by day. Test days: seeds
0-99. Validation days: 500,000-500,009. Training days: 1,000,000 and above.

**Observation.** Per ambulance: position, destination, status one-hot (idle /
repositioning / dispatched / on scene), estimated time until free. Then: time of day
(sin/cos), calls per zone in the past hour, one-hot of the ambulance being repositioned.
Per-station features (on by default, `--raw-obs` turns them off): travel time,
share of this hour's and next hour's demand the station would newly cover, and idle count
at that station. These follow the coverage basis functions of Maxwell et al. (2010).
Main city: **100-dimensional** observation (68 without station features).

**Action.** Station index for the ambulance being repositioned.

**Reward** for calls reached until the next decision:
`-(sum of response times + 10 × calls over 8 min + coverage_weight × coverage) × 0.1`.
`info["tau"]` = minutes until next decision; all agents discount by γ^τ.

## Parameters

| Parameter | Value | How chosen |
|---|---|---|
| Speed, dispatch delay | 0.5 cells/min, 1 min | First guess (~30 km/h, 1 km cells) |
| Service time | Lognormal, mean 35 min, CV 0.5 | Reasonable first guess (not fitted to data); `nyc` config can fit from real data but was not used in reported experiments; fitting to real data is future work |
| Response threshold / late penalty | 8 min / 10 per late call | First guess |
| Tiny city demand | West 0.2 calls/h, east 1.0 calls/h | Utilization ≈ 0.4 |
| Main city demand | 2.0 calls/h total | At 3.3 calls/h only queueing mattered |
| Big city demand | 4.8 calls/h total | 2.0 × 12 ambulances / 5 |
| Tabular step size | 1 / visits^0.7 | Constant 0.05 gave 11.19 min; decaying → 10.25 |
| DQN | lr 1e-4, batch 128, target every 2000, ε 1→0.05 over 30% | 2 trials on validation |
| PPO | lr 3e-4, rollout 2048, 10 epochs, batch 256, clip 0.2, entropy 0.01, λ 0.95 | Standard values (Schulman et al. 2017) |
| Coverage weight | 5 | First guess |
| Entropy coefficient | Tried 0.001 and 0.003; selected 0.003 on validation | 5 seeds each |
| Fairness weight | Tried 0.3, 0.5, 1.0; none selected (both exceeded validation cutoff) | 5 seeds each |

## Pretrained models

All trained model checkpoints are included in `results/runs/` (all under 2 MB each).
`make_report_figures.py` uses `results/runs/big_ppo_long15_s0.pt` to regenerate the
big-city stations-by-hour heatmap without retraining.

## Team contributions

We worked as a pair on all parts of the project in joint sessions: problem
formulation, the simulator and environment, the agents, the experiments, the
analysis and the report. Each of us took the lead on one area:

| Area | Files | Lead |
|---|---|---|
| Simulator, city configurations, environment and reward; baselines, metrics and evaluation; tests; NYC data processing; demand-shift experiment | `ambulance_rl/simulator.py`, `config.py`, `env.py`, `baselines.py`, `metrics.py`, `evaluate.py`, `tests/`, `scripts/run_baselines.py`, `process_nyc.py`, `eval_shift.py` | Akati Satvika Reddy |
| RL agents (tabular Q, Double DQN, PPO, multi-agent PPO); training, analysis and figure scripts; experiment runs and results | `ambulance_rl/tabular_q.py`, `dqn.py`, `ppo.py`, `ppo_multi.py`, `deep_common.py`, `loading.py`, `scripts/train_*.py`, `sb3_check.py`, `analyze.py`, `eval_fairness_val.py`, `make_report_figures.py`, `run_all.sh`, `results/` | Hasini Kavuru |

Both of us reviewed and tested all of the code and wrote the report together.

## Attribution

> Stable-Baselines3 is used only in `scripts/sb3_check.py`.
> Libraries used: PyTorch, Gymnasium, NumPy, Matplotlib, pandas.

See `ATTRIBUTION.md` for a full statement.

## AI assistance
> The project idea, problem formulation, and proposal are the team's own
> work. The code in this repository was written with the help of Claude (Anthropic), and reviewed by the team. Stable-Baselines3 is used only in
> `scripts/sb3_check.py` to validate our PPO implementation.
