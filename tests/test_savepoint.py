"""Tests for savepoint.

The simulator is validated against the closed-form Daly overhead so the reported
goodput numbers are trustworthy rather than an artifact of the event loop.
"""

import math

import numpy as np
import pytest

from savepoint import (
    TrainConfig,
    optimal_interval,
    young_daly_interval,
    overhead_fraction,
    MTBFEstimator,
    simulate,
)


def test_young_daly_closed_form():
    tau = young_daly_interval(blocking_stall=100.0, mtbf=10000.0)
    assert tau == pytest.approx(math.sqrt(2 * 100.0 * 10000.0))


def test_overhead_minimized_at_optimal_interval():
    b, M, R = 60.0, 14400.0, 300.0
    tau_star = optimal_interval(b, M)
    base = overhead_fraction(tau_star, b, R, M)
    # Perturbing the interval in either direction must not lower the overhead.
    for factor in (0.5, 0.7, 1.4, 2.0):
        assert overhead_fraction(tau_star * factor, b, R, M) >= base - 1e-12


def test_simulator_matches_analytic_overhead_synchronous():
    # Synchronous checkpointing, stationary failures. Simulated overhead should
    # track the first-order Daly overhead closely.
    cfg = TrainConfig.synchronous(step_time=1.0, ckpt_cost=60.0,
                                   restart_cost=300.0, mtbf=14400.0)
    tau = optimal_interval(cfg.blocking_stall, cfg.mtbf)
    res = simulate(cfg, target_useful=3_000_000.0, trials=400, interval=tau, seed=1)
    analytic = overhead_fraction(tau, cfg.blocking_stall, cfg.restart_cost, cfg.mtbf)
    # Within 15 percent relative: the closed form is first order, the simulator
    # is exact, so a small gap is expected but they must agree in magnitude.
    assert res.overhead_mean == pytest.approx(analytic, rel=0.15)


def test_optimal_beats_too_frequent_and_too_rare():
    cfg = TrainConfig.synchronous(step_time=1.0, ckpt_cost=60.0,
                                  restart_cost=300.0, mtbf=14400.0)
    tau = optimal_interval(cfg.blocking_stall, cfg.mtbf)
    target = 3_000_000.0
    best = simulate(cfg, target, trials=200, interval=tau, seed=2)
    too_frequent = simulate(cfg, target, trials=200, interval=tau / 8, seed=2)
    too_rare = simulate(cfg, target, trials=200, interval=tau * 8, seed=2)
    assert best.goodput_mean > too_frequent.goodput_mean
    assert best.goodput_mean > too_rare.goodput_mean


def test_async_beats_sync_at_matched_conditions():
    # Same write cost, but async only blocks for a short snapshot. It should
    # deliver strictly higher goodput.
    sync = TrainConfig.synchronous(step_time=1.0, ckpt_cost=120.0,
                                   restart_cost=600.0, mtbf=14400.0)
    async_cfg = TrainConfig.asynchronous(step_time=1.0, snapshot_stall=3.0,
                                         flush_time=120.0, restart_cost=600.0,
                                         mtbf=14400.0)
    target = 3_000_000.0
    sync_res = simulate(sync, target, trials=200,
                        interval=optimal_interval(sync.blocking_stall, sync.mtbf), seed=3)
    async_res = simulate(async_cfg, target, trials=200,
                         interval=optimal_interval(async_cfg.blocking_stall, async_cfg.mtbf), seed=3)
    assert async_res.goodput_mean > sync_res.goodput_mean


def test_mtbf_estimator_converges():
    true_mtbf = 8000.0
    est = MTBFEstimator(prior_mtbf=2000.0, blocking_stall=3.0, min_alpha=0.02)
    rng = np.random.default_rng(0)
    for _ in range(500):
        est.observe(rng.exponential(true_mtbf))
    # Should land within 20 percent of the true mean.
    assert est.mtbf == pytest.approx(true_mtbf, rel=0.2)
