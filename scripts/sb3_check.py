"""Check our PPO against Stable-Baselines3 PPO (Raffin et al., 2021) on the tiny city.

SB3 uses one fixed discount per step, not gamma**tau. To make the two comparable we
give SB3 gamma_step = 0.995 ** (mean minutes between decisions), measured here.
Same network size and PPO hyperparameters as ours. SB3 is used only for this check.

Usage: python scripts/sb3_check.py --seeds 3 --steps 60000
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from stable_baselines3 import PPO

from ambulance_rl.config import tiny_config
from ambulance_rl.baselines import home_station
from ambulance_rl.env import AmbulanceEnv
from ambulance_rl.evaluate import TRAIN_SEED_BASE, evaluate


class TrainingDays(AmbulanceEnv):
    """Same env, but reset() without a seed walks through this run's training days."""
    def __init__(self, cfg, seed):
        super().__init__(cfg)
        self._day, self._run_seed = 0, seed

    def reset(self, *, seed=None, options=None):
        while True:
            day = TRAIN_SEED_BASE + 50_000 + self._run_seed * 100_000 + self._day
            self._day += 1
            obs, info = super().reset(seed=day if seed is None else seed)
            if self.sim.pending is not None or seed is not None:
                return obs, info


def mean_tau(cfg, days=50):
    env, taus = AmbulanceEnv(cfg), []
    for s in range(TRAIN_SEED_BASE + 90_000, TRAIN_SEED_BASE + 90_000 + days):
        env.reset(seed=s)
        done = False
        while not done:
            _, _, done, _, info = env.step(home_station(None, env.sim) if env.sim.pending is not None else 0)
            taus.append(info["tau"])
    return float(np.mean(taus))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--steps", type=int, default=60_000)
    args = p.parse_args()
    torch.set_num_threads(1)
    cfg = tiny_config(reward_scale=0.1)
    tau = mean_tau(cfg)
    gamma_step = 0.995 ** tau
    print(f"mean minutes between decisions: {tau:.1f} -> SB3 gamma per step {gamma_step:.3f}")

    results = []
    for seed in range(args.seeds):
        model = PPO("MlpPolicy", TrainingDays(cfg, seed), n_steps=2048, batch_size=256, n_epochs=10,
                    learning_rate=3e-4, gamma=gamma_step, gae_lambda=0.95, clip_range=0.2,
                    ent_coef=0.01, vf_coef=0.5, max_grad_norm=0.5,
                    policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128])),
                    seed=seed, verbose=0, device="cpu")
        model.learn(total_timesteps=args.steps)
        m = evaluate(cfg, lambda obs, sim: int(model.predict(obs, deterministic=True)[0]))
        results.append(m["mean"])
        print(f"SB3 PPO seed {seed}: test mean {m['mean']:.2f} min, <=8 min {m['pct_within']:.1f}%",
              flush=True)

    out = {"gamma_step": gamma_step, "mean_tau": tau, "steps": args.steps, "test_means": results}
    os.makedirs("results", exist_ok=True)
    with open("results/sb3_check.json", "w") as f:
        json.dump(out, f, indent=1)
    print(f"SB3 PPO: {np.mean(results):.2f} ± "
          f"{1.96 * np.std(results, ddof=1) / np.sqrt(len(results)) if len(results) > 1 else 0:.2f} min")


if __name__ == "__main__":
    main()
