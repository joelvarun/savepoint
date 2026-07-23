"""Discrete-event Monte Carlo simulator for training goodput under failures.

The run is simulated one checkpoint cycle at a time. Each cycle steps for the
checkpoint interval (accumulating useful work), then takes a checkpoint (a
blocking snapshot stall, followed by an overlapped flush that makes the
checkpoint durable). Failures arrive as a Poisson process in wallclock time.
On a failure, all useful work since the last durable checkpoint is discarded and
a restart cost is paid.

Goodput is the target useful work divided by the total wallclock taken to commit
it durably. It captures three kinds of waste: checkpoint stalls, work redone
after failures, and restart time.
"""

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from .model import TrainConfig
from .policy import MTBFEstimator


@dataclass
class SimResult:
    goodput_mean: float
    goodput_std: float
    overhead_mean: float          # wallclock / useful - 1
    failures_mean: float
    interval_used_mean: float     # mean checkpoint interval actually applied
    trials: int


def _one_trial(cfg: TrainConfig, target_useful: float, rng: np.random.Generator,
               interval: Optional[float], estimator: Optional[MTBFEstimator],
               mtbf_fn: Optional[Callable[[float], float]]) -> tuple:
    """Simulate one run, advancing one failure-free segment at a time.

    Within a segment the checkpoint interval tau is fixed, so the run is a
    regular sequence of cycles: tau seconds of useful work, then a blocking
    stall b, then a background flush of length flush before the checkpoint is
    durable. Cycle k finishes its stall at seg_start + k * (tau + b) and becomes
    durable flush seconds later. This lets each segment be resolved in closed
    form against the drawn failure time instead of stepped cycle by cycle.
    """
    import math

    b = cfg.blocking_stall
    flush = cfg.flush_time
    R = cfg.restart_cost
    cycle = tau_plus_b = None  # set per segment

    def mtbf_at(w: float) -> float:
        return mtbf_fn(w) if mtbf_fn is not None else cfg.mtbf

    wall = 0.0
    committed = 0.0         # useful work made durable; a failure restarts here
    seg_start_wall = 0.0
    n_failures = 0
    interval_sum = 0.0
    interval_cycles = 0

    tau = estimator.interval() if estimator is not None else float(interval)

    while committed < target_useful:
        cycle = tau + b
        ttf = rng.exponential(mtbf_at(wall))
        fail_wall = wall + ttf

        remaining = target_useful - committed
        cycles_needed = int(math.ceil(remaining / tau))
        finish_wall = wall + cycles_needed * cycle + flush

        if finish_wall <= fail_wall:
            # The run completes in this segment before any failure.
            wall = finish_wall
            interval_sum += tau * cycles_needed
            interval_cycles += cycles_needed
            committed = target_useful
            break

        # A failure interrupts this segment. Count checkpoints that became
        # durable (stall end plus flush) at or before the failure.
        durable = int(math.floor((fail_wall - wall - flush) / cycle))
        if durable < 0:
            durable = 0
        committed = min(target_useful, committed + durable * tau)
        interval_sum += tau * durable
        interval_cycles += durable

        n_failures += 1
        wall = fail_wall + R
        if estimator is not None:
            estimator.observe(fail_wall - seg_start_wall)
            tau = estimator.interval()
        seg_start_wall = wall

    goodput = target_useful / wall
    overhead = wall / target_useful - 1.0
    mean_interval = interval_sum / interval_cycles if interval_cycles else float(tau)
    return goodput, overhead, n_failures, mean_interval


def simulate(cfg: TrainConfig, target_useful: float, trials: int = 200,
             interval: Optional[float] = None,
             estimator_factory: Optional[Callable[[], MTBFEstimator]] = None,
             mtbf_fn: Optional[Callable[[float], float]] = None,
             seed: int = 0) -> SimResult:
    """Run the Monte Carlo and return averaged goodput statistics.

    Provide exactly one of interval (a fixed checkpoint interval in seconds) or
    estimator_factory (a zero-argument callable returning a fresh MTBFEstimator
    for each trial, for the online-adaptive policy).
    """
    if (interval is None) == (estimator_factory is None):
        raise ValueError("provide exactly one of interval or estimator_factory")

    goodputs = np.empty(trials)
    overheads = np.empty(trials)
    failures = np.empty(trials)
    intervals = np.empty(trials)

    for t in range(trials):
        rng = np.random.default_rng(seed + t)
        est = estimator_factory() if estimator_factory is not None else None
        g, o, f, mi = _one_trial(cfg, target_useful, rng, interval, est, mtbf_fn)
        goodputs[t] = g
        overheads[t] = o
        failures[t] = f
        intervals[t] = mi

    return SimResult(
        goodput_mean=float(goodputs.mean()),
        goodput_std=float(goodputs.std()),
        overhead_mean=float(overheads.mean()),
        failures_mean=float(failures.mean()),
        interval_used_mean=float(intervals.mean()),
        trials=trials,
    )
