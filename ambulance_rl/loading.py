"""Load a trained run (results/runs/<name>.json + .pt) back into a policy."""
from __future__ import annotations

import json

import torch

from .config import CONFIGS
from .deep_common import greedy_policy, mlp
from .env import AmbulanceEnv
from .ppo import ActorCritic
from .ppo_multi import MultiPolicy


def run_config(args: dict, **overrides):
    """Rebuild the city config a run was trained with (plus any overrides, e.g. shift)."""
    kw = dict(coverage_weight=args.get("coverage_weight", 0.0),
              reward_scale=args.get("reward_scale", 0.1),
              station_features=not args.get("raw_obs", False),
              fairness_weight=args.get("fairness_weight", 0.0),
              fair_late_penalty=not args.get("fair_time_only", False),
              mask_occupied=args.get("mask_occupied", False))
    kw.update(overrides)
    return CONFIGS[args["config"]](**kw)


def load_policy(json_path: str, **cfg_overrides):
    """Returns (cfg, policy). cfg_overrides change the test conditions, not the network."""
    with open(json_path) as f:
        args = json.load(f)["args"]
    cfg = run_config(args, **cfg_overrides)
    env = AmbulanceEnv(cfg)
    algo = args["algo"]
    if algo == "dqn":
        net = mlp(env.obs_dim, cfg.n_stations)
    elif algo == "ppo":
        net = ActorCritic(env.obs_dim, cfg.n_stations)
    else:
        net = MultiPolicy(env.obs_dim, cfg.n_stations, cfg.n_ambulances)
    net.load_state_dict(torch.load(json_path.replace(".json", ".pt")))
    net.eval()
    return cfg, (net.policy() if algo == "ippo" else greedy_policy(net))
