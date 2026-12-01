"""SMDP Proximal Policy Optimization (Schulman et al., 2017) with GAE (Schulman et al., 2016).

Because decisions are irregularly spaced, the per-step discount is gamma**tau:
    delta_t = r_t + gamma**tau_t * V(s_{t+1}) - V(s_t)
    A_t     = delta_t + gamma**tau_t * lambda * A_{t+1}
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .deep_common import DayStream, greedy_policy, mlp, set_seed, validation_score
from .env import AmbulanceEnv


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, n_act, hidden=128):
        super().__init__()
        self.pi = mlp(obs_dim, n_act, hidden)
        self.v = mlp(obs_dim, 1, hidden)
        # Small final layer: start close to a uniform policy (common PPO practice).
        nn.init.orthogonal_(self.pi[-1].weight, gain=0.01)
        nn.init.zeros_(self.pi[-1].bias)

    def forward(self, x):          # logits, so greedy_policy() can use this module directly
        return self.pi(x)

    def dist_value(self, x, mask=None):
        """mask: bool tensor, False = action not allowed (its logit is pushed to -1e9)."""
        logits = self.pi(x)
        if mask is not None:
            logits = logits.masked_fill(~mask, -1e9)
        return torch.distributions.Categorical(logits=logits), self.v(x).squeeze(-1)


def train_ppo(cfg, total_steps=300_000, seed=0, rollout=2048, epochs=10, minibatch=256,
              lr=3e-4, clip=0.2, ent_coef=0.01, vf_coef=0.5, gamma=0.995, lam=0.95,
              max_grad=0.5, hidden=128, eval_every=10_000, log=print):
    """Returns (actor-critic, info dict with training and validation curves)."""
    set_seed(seed)
    env = AmbulanceEnv(cfg)
    days = DayStream(env, seed)
    ac = ActorCritic(env.obs_dim, cfg.n_stations, hidden)
    opt = torch.optim.Adam(ac.parameters(), lr=lr, eps=1e-5)

    train_curve, val_curve = [], []
    obs = days.reset()
    step, next_eval = 0, eval_every
    while step < total_steps:
        n = min(rollout, total_steps - step)
        S = np.zeros((n, env.obs_dim), np.float32)
        A, LP, V, R, TAU, D = (np.zeros(n, np.float32) for _ in range(6))
        M = np.ones((n, cfg.n_stations), bool)
        for t in range(n):
            M[t] = env.sim.action_mask()
            with torch.no_grad():
                dist, v = ac.dist_value(torch.as_tensor(obs).unsqueeze(0),
                                        torch.as_tensor(M[t]).unsqueeze(0))
                a = dist.sample()
            S[t], A[t], LP[t], V[t] = obs, a.item(), dist.log_prob(a).item(), v.item()
            obs, r, done, _, info = env.step(int(a.item()))
            R[t], TAU[t], D[t] = r, info["tau"], float(done)
            step += 1
            if done:
                train_curve.append((step, info["episode_metrics"]["mean"]))
                obs = days.reset()

        # GAE with time-dependent discount. Bootstrap from the state after the rollout.
        with torch.no_grad():
            next_v = ac.dist_value(torch.as_tensor(obs).unsqueeze(0))[1].item()
        adv, next_adv = np.zeros(n, np.float32), 0.0
        for t in reversed(range(n)):
            g, live = gamma ** TAU[t], 1.0 - D[t]
            delta = R[t] + g * next_v * live - V[t]
            next_adv = delta + g * lam * live * next_adv
            adv[t], next_v = next_adv, V[t]
        ret = adv + V

        S_t, A_t, LP_t, M_t = map(torch.as_tensor, (S, A.astype(np.int64), LP, M))
        ADV_t, RET_t = torch.as_tensor(adv), torch.as_tensor(ret)
        for _ in range(epochs):
            for idx in torch.randperm(n).split(minibatch):
                dist, v = ac.dist_value(S_t[idx], M_t[idx])
                ratio = torch.exp(dist.log_prob(A_t[idx]) - LP_t[idx])
                a_b = ADV_t[idx]
                a_b = (a_b - a_b.mean()) / (a_b.std() + 1e-8)
                pg = -torch.min(ratio * a_b, torch.clamp(ratio, 1 - clip, 1 + clip) * a_b).mean()
                loss = pg + vf_coef * (RET_t[idx] - v).pow(2).mean() - ent_coef * dist.entropy().mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), max_grad)
                opt.step()

        if eval_every and step >= next_eval:
            next_eval += eval_every
            v = validation_score(cfg, greedy_policy(ac))
            val_curve.append((step, v))
            with torch.no_grad():
                ent = ac.dist_value(S_t, M_t)[0].entropy().mean().item()
            log(f"  ppo seed {seed} step {step:>7}: entropy {ent:.2f}  validation mean {v:.2f} min")

    return ac, {"train_curve": train_curve, "val_curve": val_curve}
