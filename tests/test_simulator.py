"""Sanity checks for the simulator and environment. Run with: pytest -q"""
import warnings

import numpy as np
import pytest

from ambulance_rl import AmbulanceEnv, Simulator, Status, main_config, tiny_config
from ambulance_rl.baselines import BASELINES, home_station
from ambulance_rl.evaluate import run_day
from ambulance_rl.simulator import point_on_path


def test_no_calls_means_nothing_happens():
    cfg = tiny_config(hourly_rates=np.zeros((2, 24)))
    env = AmbulanceEnv(cfg)
    env.reset(seed=0)
    assert env.sim.calls == [] and env.sim.done
    _, reward, terminated, _, _ = env.step(0)
    assert terminated and reward == 0.0
    for amb in env.sim.ambulances:
        assert amb.status == Status.IDLE and amb.station == amb.home


def test_first_response_time_is_exact():
    """One ambulance at home, so the first call's response time is known exactly."""
    cfg = tiny_config(home_stations=[1])
    sim = Simulator(cfg)
    sim.reset(seed=3)
    sim.run_until_decision()
    first = sim.calls[0]
    expected = cfg.dispatch_delay + cfg.travel_time(cfg.station_xy[1], first.cell, first.time)
    assert first.response_time == pytest.approx(expected)


@pytest.mark.parametrize("make_cfg", [tiny_config, main_config])
@pytest.mark.parametrize("policy", list(BASELINES.values()))
def test_every_call_is_reached_and_not_too_fast(make_cfg, policy):
    cfg = make_cfg()
    env = AmbulanceEnv(cfg)
    for seed in range(5):
        run_day(env, policy, seed)
        for c in env.sim.calls:
            assert c.response_time is not None
            # Can't beat the dispatch delay plus driving from the nearest station...
            # ...unless the ambulance was already out on the road, so only check the delay.
            assert c.response_time >= cfg.dispatch_delay - 1e-9


def test_same_seed_gives_same_calls_for_every_policy():
    cfg = main_config()
    env = AmbulanceEnv(cfg)
    signatures = []
    for policy in BASELINES.values():
        run_day(env, policy, seed=42)
        signatures.append([(c.time, c.cell, c.service_time) for c in env.sim.calls])
    assert all(s == signatures[0] for s in signatures)


def test_rewards_add_up_to_response_times():
    cfg = tiny_config(late_penalty=0.0, coverage_weight=0.0)
    env = AmbulanceEnv(cfg)
    env.reset(seed=7)
    before_first_decision = sum(env.sim.calls[i].response_time for i in env.sim.reached)
    total, terminated = 0.0, False
    while not terminated:
        _, r, terminated, _, _ = env.step(home_station(None, env.sim))
        total += r
    all_rts = sum(c.response_time for c in env.sim.calls)
    assert -total == pytest.approx(all_rts - before_first_decision)


def test_tau_is_positive_and_sums_to_elapsed_time():
    env = AmbulanceEnv(tiny_config())
    env.reset(seed=1)
    start, taus, terminated = env.sim.t, [], False
    while not terminated:
        _, _, terminated, _, info = env.step(1)
        taus.append(info["tau"])
    assert all(t >= 0 for t in taus)
    assert sum(taus) == pytest.approx(env.sim.t - start)


def test_point_on_path_moves_rows_then_columns():
    assert point_on_path((0, 0), (2, 2), 0.25) == (1, 0)
    assert point_on_path((0, 0), (2, 2), 0.75) == (2, 1)
    assert point_on_path((3, 3), (3, 3), 0.5) == (3, 3)


def test_moving_ambulance_can_be_dispatched_en_route():
    """Sending ambulances to far stations should sometimes get them dispatched mid-route,
    and the response must then start from a point between stations."""
    cfg = main_config()
    env = AmbulanceEnv(cfg)
    run_day(env, lambda obs, sim: cfg.n_stations - 1 - sim.pending % 2, seed=0)
    assert env.sim.n_en_route_dispatches > 0


def test_gymnasium_api():
    from gymnasium.utils.env_checker import check_env
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        check_env(AmbulanceEnv(main_config()), skip_render_check=True)


def test_baselines_pick_valid_stations():
    cfg = main_config()
    env = AmbulanceEnv(cfg)
    env.reset(seed=0)
    for policy in BASELINES.values():
        a = policy(None, env.sim)
        assert 0 <= a < cfg.n_stations


def test_dqn_and_ppo_run_end_to_end():
    from ambulance_rl.dqn import train_dqn
    from ambulance_rl.ppo import train_ppo
    from ambulance_rl.deep_common import greedy_policy
    cfg = tiny_config(reward_scale=0.1)
    env = AmbulanceEnv(cfg)
    for trainer in (train_dqn, train_ppo):
        net, info = trainer(cfg, total_steps=400, seed=0, eval_every=0, log=lambda m: None,
                            **({"learn_start": 100} if trainer is train_dqn else {"rollout": 200}))
        assert len(info["train_curve"]) > 0
        run_day(env, greedy_policy(net), seed=0)
        assert all(c.response_time is not None for c in env.sim.calls)


def test_fairness_reward_weights_zones_equally():
    cfg = main_config(fairness_weight=1.0, late_penalty=0.0)
    share = cfg.hourly_rates.sum(axis=1) / cfg.hourly_rates.sum()
    assert np.sum(share * cfg.zone_fair_weight) == pytest.approx(1.0)
    env = AmbulanceEnv(cfg)
    env.reset(seed=2)
    seen = len(env.sim.reached)
    total, terminated = 0.0, False
    while not terminated:
        _, r, terminated, _, _ = env.step(0)
        total += r
    later = [env.sim.calls[i] for i in env.sim.reached[seen:]]
    expected = sum(c.response_time * cfg.zone_fair_weight[c.zone] for c in later)
    assert -total == pytest.approx(expected)


def test_shift_changes_calls_but_not_planned_rates():
    base, shifted = main_config(), main_config(shift=(15, 0, 24, 5.0))
    assert np.allclose(base.hourly_rates, shifted.hourly_rates)
    count = lambda cfg: sum(sum(c.zone == 15 for c in _day(cfg, s)) for s in range(30))
    assert count(shifted) > 2 * count(base)


def _day(cfg, seed):
    sim = Simulator(cfg)
    sim.reset(seed)
    return sim.calls


def test_big_city_and_multi_agent_run():
    from ambulance_rl.config import big_config
    from ambulance_rl.ppo_multi import train_ippo
    cfg = big_config()
    run_day(AmbulanceEnv(cfg), BASELINES["max_coverage"], seed=0)
    mp, info = train_ippo(tiny_config(reward_scale=0.1), total_steps=400, rollout=200,
                          eval_every=0, log=lambda m: None)
    env = AmbulanceEnv(tiny_config())
    run_day(env, mp.policy(), seed=0)
    assert all(c.response_time is not None for c in env.sim.calls)


def _fair_total(cfg, seed=2):
    env = AmbulanceEnv(cfg)
    env.reset(seed=seed)
    seen = len(env.sim.reached)
    total, terminated = 0.0, False
    while not terminated:
        _, r, terminated, _, _ = env.step(0)
        total += r
    return -total, [env.sim.calls[i] for i in env.sim.reached[seen:]]


def test_fairness_weights_late_penalty_too():
    cfg = main_config(fairness_weight=1.0)
    cost, later = _fair_total(cfg)
    expected = sum(cfg.zone_fair_weight[c.zone]
                   * (c.response_time + cfg.late_penalty * (c.response_time > cfg.threshold))
                   for c in later)
    assert cost == pytest.approx(expected)


def test_fair_time_only_keeps_late_penalty_unweighted():
    cfg = main_config(fairness_weight=1.0, fair_late_penalty=False)
    cost, later = _fair_total(cfg)
    expected = sum(cfg.zone_fair_weight[c.zone] * c.response_time
                   + cfg.late_penalty * (c.response_time > cfg.threshold) for c in later)
    assert cost == pytest.approx(expected)


def test_mask_rules_out_occupied_stations():
    from ambulance_rl.config import big_config
    cfg = big_config(mask_occupied=True)
    env = AmbulanceEnv(cfg)
    env.reset(seed=0)
    checked = 0
    while env.sim.pending is not None:
        sim = env.sim
        occupied = {o.station for o in sim.ambulances
                    if o.available and o.id != sim.pending and o.station is not None}
        mask = sim.action_mask()
        assert set(np.flatnonzero(~mask)) == occupied
        checked += len(occupied)
        env.step(int(np.flatnonzero(mask)[0]))
    assert checked > 0
    assert AmbulanceEnv(big_config()).sim.cfg.mask_occupied is False


def test_masked_ppo_runs_and_never_picks_masked_station():
    from ambulance_rl.ppo import train_ppo
    from ambulance_rl.deep_common import greedy_policy
    cfg = main_config(reward_scale=0.1, mask_occupied=True)
    net, info = train_ppo(cfg, total_steps=300, rollout=150, seed=0, eval_every=0,
                          log=lambda m: None)
    pol = greedy_policy(net)
    env = AmbulanceEnv(cfg)

    def checked(obs, sim):
        a = pol(obs, sim)
        assert sim.action_mask()[a]
        return a
    run_day(env, checked, seed=0)
    assert all(c.response_time is not None for c in env.sim.calls)
