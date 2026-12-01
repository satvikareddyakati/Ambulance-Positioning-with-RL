"""SMDP Deep Q-Network (Mnih et al., 2015) with Double-DQN targets (van Hasselt et al., 2016).

Target:  y = r + gamma**tau * Q_target(s', argmax_a' Q(s', a'))   (0 if s' is terminal)
where tau is the minutes between the two decisions.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .deep_common import DayStream, greedy_policy, mlp, set_seed, validation_score
from .env import AmbulanceEnv


class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int):
        self.s = np.zeros((capacity, obs_dim), np.float32)
        self.s2 = np.zeros((capacity, obs_dim), np.float32)
        self.a = np.zeros(capacity, np.int64)
        self.r = np.zeros(capacity, np.float32)
        self.tau = np.zeros(capacity, np.float32)
        self.done = np.zeros(capacity, np.float32)
        self.capacity, self.i, self.full = capacity, 0, False

    def add(self, s, a, r, tau, s2, done):
        self.s[self.i], self.a[self.i], self.r[self.i] = s, a, r
        self.tau[self.i], self.s2[self.i], self.done[self.i] = tau, s2, done
        self.i = (self.i + 1) % self.capacity
        self.full = self.full or self.i == 0

    def __len__(self):
        return self.capacity if self.full else self.i

    def sample(self, n, rng):
        idx = rng.integers(len(self), size=n)
        return tuple(torch.as_tensor(x[idx]) for x in
                     (self.s, self.a, self.r, self.tau, self.s2, self.done))


def train_dqn(cfg, total_steps=200_000, seed=0, lr=1e-4, batch_size=128, buffer_size=100_000,
              gamma=0.995, double=True, target_every=2_000, learn_start=2_000,
              eps_start=1.0, eps_end=0.05, eps_frac=0.3, hidden=128, eval_every=10_000,
              log=print):
    """Returns (network, info dict with training and validation curves).

    Defaults come from one round of tuning on the main city, seed 0, judged on the
    10 validation days (never the test days): lr 5e-4 / batch 64 / target every
    1,000 / eps over 50% of 150k steps ended at 10.13 min; these settings ended at
    9.38 min. Tuning was two trials in total; say so in the report.
    """
    if cfg.mask_occupied:
        raise NotImplementedError("action masking is only implemented for PPO")
    rng = set_seed(seed)
    env = AmbulanceEnv(cfg)
    days = DayStream(env, seed)
    n_act = cfg.n_stations
    q = mlp(env.obs_dim, n_act, hidden)
    q_tgt = mlp(env.obs_dim, n_act, hidden)
    q_tgt.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=lr)
    buf = ReplayBuffer(buffer_size, env.obs_dim)

    train_curve, val_curve, losses = [], [], []
    obs = days.reset()
    for step in range(1, total_steps + 1):
        eps = max(eps_end, eps_start - (eps_start - eps_end) * step / (eps_frac * total_steps))
        if rng.random() < eps:
            a = int(rng.integers(n_act))
        else:
            with torch.no_grad():
                a = int(q(torch.as_tensor(obs).unsqueeze(0)).argmax().item())
        obs2, r, done, _, info = env.step(a)
        buf.add(obs, a, r, info["tau"], obs2, float(done))
        obs = obs2
        if done:
            train_curve.append((step, info["episode_metrics"]["mean"]))
            obs = days.reset()

        if step >= learn_start:
            s, a_b, r_b, tau_b, s2, d_b = buf.sample(batch_size, rng)
            q_sa = q(s).gather(1, a_b.unsqueeze(1)).squeeze(1)
            with torch.no_grad():
                if double:
                    a2 = q(s2).argmax(dim=1, keepdim=True)
                    q_next = q_tgt(s2).gather(1, a2).squeeze(1)
                else:
                    q_next = q_tgt(s2).max(dim=1).values
                target = r_b + (gamma ** tau_b) * (1.0 - d_b) * q_next
            loss = F.smooth_l1_loss(q_sa, target)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(q.parameters(), 10.0)
            opt.step()
            losses.append(loss.item())
            if step % target_every == 0:
                q_tgt.load_state_dict(q.state_dict())

        if eval_every and step % eval_every == 0:
            v = validation_score(cfg, greedy_policy(q))
            val_curve.append((step, v))
            recent = np.mean(losses[-1000:]) if losses else float("nan")
            log(f"  dqn seed {seed} step {step:>7}: eps {eps:.2f}  loss {recent:.4f}  "
                f"validation mean {v:.2f} min")

    return q, {"train_curve": train_curve, "val_curve": val_curve}
