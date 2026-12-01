"""Stretch goal 2: multi-agent version (independent PPO, one actor-critic per ambulance).

Each ambulance is its own agent with its own network; it sees the same observation
as the shared policy (all ambulances' positions and status), so it "can see the others".
All agents get the team reward. From agent i's point of view, one transition runs from
one of its decisions to its next one: the reward is everything the team earned in
between, and tau is the time that passed. This makes each agent's problem its own
semi-MDP, so the same gamma**tau GAE as single-agent PPO applies.
Compare with the shared policy in ppo.py, which pools every ambulance's experience.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .deep_common import DayStream, set_seed, validation_score
from .ppo import ActorCritic


class MultiPolicy(nn.Module):
    """Holds one ActorCritic per ambulance; acts with the waiting ambulance's network."""

    def __init__(self, obs_dim, n_act, n_agents, hidden=128):
        super().__init__()
        self.agents = nn.ModuleList(ActorCritic(obs_dim, n_act, hidden) for _ in range(n_agents))

    def policy(self):
        @torch.no_grad()
        def act(obs, sim):
            logits = self.agents[sim.pending](torch.as_tensor(obs).unsqueeze(0))
            return int(logits.argmax(dim=1).item())
        return act


def _update(ac, opt, batch, gamma, lam, clip, epochs, minibatch, ent_coef, vf_coef, max_grad):
    S, A, LP, V, R, TAU, D, S_last_v = batch
    n = len(A)
    adv, next_adv, next_v = np.zeros(n, np.float32), 0.0, S_last_v
    for t in reversed(range(n)):
        g, live = gamma ** TAU[t], 1.0 - D[t]
        delta = R[t] + g * next_v * live - V[t]
        next_adv = delta + g * lam * live * next_adv
        adv[t], next_v = next_adv, V[t]
    ret = adv + np.asarray(V, np.float32)
    S_t = torch.as_tensor(np.asarray(S, np.float32))
    A_t = torch.as_tensor(np.asarray(A, np.int64))
    LP_t = torch.as_tensor(np.asarray(LP, np.float32))
    ADV_t, RET_t = torch.as_tensor(adv), torch.as_tensor(ret)
    for _ in range(epochs):
        for idx in torch.randperm(n).split(minibatch):
            dist, v = ac.dist_value(S_t[idx])
            ratio = torch.exp(dist.log_prob(A_t[idx]) - LP_t[idx])
            a_b = (ADV_t[idx] - ADV_t[idx].mean()) / (ADV_t[idx].std() + 1e-8)
            pg = -torch.min(ratio * a_b, torch.clamp(ratio, 1 - clip, 1 + clip) * a_b).mean()
            loss = pg + vf_coef * (RET_t[idx] - v).pow(2).mean() - ent_coef * dist.entropy().mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(ac.parameters(), max_grad)
            opt.step()


def train_ippo(cfg, total_steps=600_000, seed=0, rollout=2048, epochs=10, minibatch=256,
               lr=3e-4, clip=0.2, ent_coef=0.01, vf_coef=0.5, gamma=0.995, lam=0.95,
               max_grad=0.5, hidden=128, eval_every=10_000, log=print):
    """rollout = total decisions per update round (shared across agents)."""
    from .env import AmbulanceEnv
    if cfg.mask_occupied:
        raise NotImplementedError("action masking is only implemented for PPO")
    set_seed(seed)
    env = AmbulanceEnv(cfg)
    days = DayStream(env, seed)
    n_ag = cfg.n_ambulances
    mp = MultiPolicy(env.obs_dim, cfg.n_stations, n_ag, hidden)
    opts = [torch.optim.Adam(a.parameters(), lr=lr, eps=1e-5) for a in mp.agents]

    train_curve, val_curve = [], []
    obs = days.reset()
    step, next_eval = 0, eval_every
    while step < total_steps:
        bufs = [{"S": [], "A": [], "LP": [], "V": [], "R": [], "TAU": [], "D": []} for _ in range(n_ag)]
        open_tr = [None] * n_ag      # agent -> index of its unfinished transition
        t_start = [0.0] * n_ag
        for _ in range(min(rollout, total_steps - step)):
            i = env.sim.pending
            if open_tr[i] is not None:                      # close agent i's last transition
                bufs[i]["TAU"][open_tr[i]] = env.sim.t - t_start[i]
                bufs[i]["D"][open_tr[i]] = 0.0
            with torch.no_grad():
                dist, v = mp.agents[i].dist_value(torch.as_tensor(obs).unsqueeze(0))
                a = dist.sample()
            b = bufs[i]
            b["S"].append(obs); b["A"].append(int(a)); b["LP"].append(dist.log_prob(a).item())
            b["V"].append(v.item()); b["R"].append(0.0); b["TAU"].append(0.0); b["D"].append(0.0)
            open_tr[i], t_start[i] = len(b["A"]) - 1, env.sim.t

            obs, r, done, _, info = env.step(int(a))
            step += 1
            for j in range(n_ag):                           # team reward to every open transition
                if open_tr[j] is not None:
                    bufs[j]["R"][open_tr[j]] += r
            if done:
                for j in range(n_ag):
                    if open_tr[j] is not None:
                        bufs[j]["TAU"][open_tr[j]] = env.sim.t - t_start[j]
                        bufs[j]["D"][open_tr[j]] = 1.0
                open_tr = [None] * n_ag
                train_curve.append((step, info["episode_metrics"]["mean"]))
                obs = days.reset()

        for j in range(n_ag):
            b = bufs[j]
            last_v = 0.0
            if open_tr[j] is not None:     # unfinished at the end of the rollout: drop it, but
                last_v = b["V"][-1]        # use its state's value to bootstrap the one before
                for k in b:
                    b[k].pop()
            if len(b["A"]) < 2:
                continue
            batch = (b["S"], b["A"], b["LP"], b["V"], b["R"], b["TAU"], b["D"], last_v)
            _update(mp.agents[j], opts[j], batch, gamma, lam, clip, epochs, minibatch,
                    ent_coef, vf_coef, max_grad)

        if eval_every and step >= next_eval:
            next_eval += eval_every
            v = validation_score(cfg, mp.policy())
            val_curve.append((step, v))
            log(f"  ippo seed {seed} step {step:>7}: validation mean {v:.2f} min")

    return mp, {"train_curve": train_curve, "val_curve": val_curve}
