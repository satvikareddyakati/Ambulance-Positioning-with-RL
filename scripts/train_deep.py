"""Train DQN or PPO for one seed, then evaluate the final policy on the 100 test days.

Usage:
    python scripts/train_deep.py --algo dqn --config main --seed 0
    python scripts/train_deep.py --algo ppo --config main --seed 0 --coverage-weight 5 --tag cov

Writes results/runs/<config>_<algo>_<tag>_s<seed>.json and a matching .pt model file.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from ambulance_rl.config import CONFIGS
from ambulance_rl.deep_common import greedy_policy
from ambulance_rl.dqn import train_dqn
from ambulance_rl.evaluate import evaluate
from ambulance_rl.ppo import train_ppo
from ambulance_rl.ppo_multi import train_ippo

DEFAULT_STEPS = {"dqn": 200_000, "ppo": 300_000, "ippo": 600_000}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=["dqn", "ppo", "ippo"], required=True)
    p.add_argument("--config", choices=CONFIGS, default="main")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--coverage-weight", type=float, default=0.0)
    p.add_argument("--fairness-weight", type=float, default=0.0)
    p.add_argument("--reward-scale", type=float, default=0.1)
    p.add_argument("--fair-time-only", action="store_true",
                   help="fairness weights on response time only, not the late penalty (v1)")
    p.add_argument("--mask-occupied", action="store_true",
                   help="PPO only: rule out stations another available ambulance holds")
    p.add_argument("--raw-obs", action="store_true",
                   help="leave out the per-station coverage features (ablation)")
    p.add_argument("--hp", nargs="*", default=[],
                   help="extra trainer settings, e.g. --hp lr=1e-4 batch_size=128")
    p.add_argument("--tag", default="plain")
    p.add_argument("--out", default="results/runs")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    cfg = CONFIGS[args.config](coverage_weight=args.coverage_weight,
                               reward_scale=args.reward_scale,
                               station_features=not args.raw_obs,
                               fairness_weight=args.fairness_weight,
                               fair_late_penalty=not args.fair_time_only,
                               mask_occupied=args.mask_occupied)
    steps = args.steps or DEFAULT_STEPS[args.algo]
    name = f"{args.config}_{args.algo}_{args.tag}_s{args.seed}"
    print(f"Training {name} for {steps} decision steps", flush=True)

    t0 = time.time()
    log = lambda msg: print(msg, flush=True)
    trainer = {"dqn": train_dqn, "ppo": train_ppo, "ippo": train_ippo}[args.algo]
    hp = {}
    for kv in args.hp:
        k, v = kv.split("=")
        hp[k] = float(v) if any(c in v for c in ".e") else int(v)
    net, info = trainer(cfg, total_steps=steps, seed=args.seed, log=log, **hp)
    minutes = (time.time() - t0) / 60

    policy = net.policy() if args.algo == "ippo" else greedy_policy(net)
    m = evaluate(cfg, policy)
    print(f"{name}: test mean {m['mean']:.2f} min, p90 {m['p90']:.2f}, "
          f"<=8 min {m['pct_within']:.1f}%  ({minutes:.1f} min of training)", flush=True)

    keep = ("mean", "p90", "pct_within", "zone_mean", "day_mean_ci95", "day_means", "n_calls")
    with open(os.path.join(args.out, name + ".json"), "w") as f:
        json.dump({"args": vars(args), "hp": hp, "steps": steps, "train_minutes": minutes,
                   "test": {k: m[k] for k in keep}, **info}, f)
    torch.save(net.state_dict(), os.path.join(args.out, name + ".pt"))


if __name__ == "__main__":
    main()
