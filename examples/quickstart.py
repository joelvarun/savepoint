"""Minimal usage example.

Run:
    python examples/quickstart.py

Picks a checkpoint interval for an asynchronous-checkpointing run and reports the
simulated goodput, then compares it to a naive synchronous default.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from savepoint import TrainConfig, optimal_interval, simulate

HOUR = 3600.0
DAY = 24 * HOUR

# A large-model run: 4 hour MTBF, 120 s synchronous write, 3 s async snapshot.
mtbf = 4 * HOUR
target = 10 * DAY

sync = TrainConfig.synchronous(step_time=2.0, ckpt_cost=120.0,
                               restart_cost=600.0, mtbf=mtbf)
async_cfg = TrainConfig.asynchronous(step_time=2.0, snapshot_stall=3.0,
                                     flush_time=120.0, restart_cost=600.0, mtbf=mtbf)

# Naive default: synchronous checkpoint every 30 minutes.
naive = simulate(sync, target, trials=200, interval=1800.0, seed=7)

# savepoint: asynchronous checkpointing at the failure-rate-optimal interval.
tau = optimal_interval(async_cfg.blocking_stall, async_cfg.mtbf)
best = simulate(async_cfg, target, trials=200, interval=tau, seed=7)

print("Optimal async interval: %.0f s (%.1f min)" % (tau, tau / 60.0))
print("Naive synchronous goodput:  %.1f%%  (wasted %.1f%%)"
      % (100 * naive.goodput_mean, 100 * (1 - naive.goodput_mean)))
print("savepoint async goodput:    %.1f%%  (wasted %.1f%%)"
      % (100 * best.goodput_mean, 100 * (1 - best.goodput_mean)))
