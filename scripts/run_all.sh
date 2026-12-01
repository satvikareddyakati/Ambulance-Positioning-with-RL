#!/bin/sh
# Full experiment set. Core experiments come first (about 2.5-3 hours on one CPU core);
# the stretch goals after them add about 2.5 hours (fair v2, masked PPO, and extended
# ablations). Colab CPU is fine. Each run writes results/runs/<name>.json; finished runs
# are skipped, so you can stop and restart this script at any time.
# Then run: python scripts/analyze.py
set -e
cd "$(dirname "$0")/.."
run() {  # run <config> <algo> <tag> <seed> <steps> [extra args...]
  c=$1; a=$2; t=$3; s=$4; n=$5; shift 5
  f="results/runs/${c}_${a}_${t}_s${s}.json"
  if [ -f "$f" ]; then echo "skip $f"; return; fi
  python scripts/train_deep.py --config "$c" --algo "$a" --tag "$t" --seed "$s" --steps "$n" "$@"
}
python scripts/train_tabular.py                         # tiny city, tabular Q, 5 seeds
for s in 0 1 2 3 4; do
  run tiny dqn plain $s 30000
  run tiny ppo plain $s 60000
done
for s in 0 1 2 3 4; do
  run main ppo plain $s 600000                          # main comparison
  run main dqn plain $s 200000
  run main ppo cov   $s 600000 --coverage-weight 5      # reward-design comparison
  run main dqn cov   $s 200000 --coverage-weight 5
  run main ppo raw   $s 600000 --raw-obs                # feature ablation
done
python scripts/sb3_check.py --seeds 3 --steps 60000
python scripts/analyze.py
echo CORE DONE

# ---- Stretch goals ----
for s in 0 1 2 3 4; do
  run main ppo  fair  $s 600000 --fairness-weight 1 --fair-time-only  # 3: fairness, v1 (time only)
  run main ppo  fair2 $s 600000 --fairness-weight 1    # 3: fairness, v2 (late penalty weighted too)
  run main ippo plain $s 600000                        # 2: multi-agent
done
for s in 0 1 2; do
  run big ppo plain $s 600000                          # 1: scaling up
  run big ppo mask  $s 600000 --mask-occupied          # 1: same, occupied stations ruled out
done
python scripts/run_baselines.py --config big > results/baselines_big.txt
# ---- Extended ablations (validation-based selection) ----
for s in 0 1 2 3 4; do
  run main ppo ent003 $s 600000 --hp ent_coef=0.003    # entropy 0.003
  run main ppo fair03 $s 600000 --fairness-weight 0.3 --fair-time-only  # fairness w=0.3, v1
  run main ppo fair05 $s 600000 --fairness-weight 0.5 --fair-time-only  # fairness w=0.5, v1
  run main ppo long12 $s 1200000                        # 1.2M steps
done
for s in 0 1 2 3 4; do
  run big ppo long15 $s 1500000                         # 1.5M steps
done
python scripts/analyze.py
python scripts/eval_shift.py                           # 4: shifted conditions
echo ALL DONE
