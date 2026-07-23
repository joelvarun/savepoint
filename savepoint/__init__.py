"""savepoint: adaptive checkpoint cadence for large-model training goodput.

Long training runs on large GPU clusters are interrupted by hardware failures.
Every failure loses the work done since the last durable checkpoint, and every
checkpoint costs time (stalling the training loop, or at least snapshotting
state). Checkpoint too often and you burn time writing state; checkpoint too
rarely and each failure throws away more work. The sweet spot depends on the
failure rate, the checkpoint cost, and whether checkpoint writes overlap with
compute.

savepoint models the training run as a discrete-event process and picks the
checkpoint interval that maximizes goodput (the fraction of wallclock spent on
useful, committed work). It supports:

  - the classic first-order optimal interval (Daly 2006)
  - an asynchronous-checkpointing model where only a short snapshot stall blocks
    the loop and the durable flush overlaps later compute
  - an online estimator that learns the failure rate from observed interrupts,
    so the cadence adapts without the mean time between failures given up front

Reference: J. T. Daly, "A higher order estimate of the optimum checkpoint
interval for restart dumps", Future Generation Computer Systems, 2006.
"""

from .model import TrainConfig
from .policy import (
    optimal_interval,
    young_daly_interval,
    overhead_fraction,
    MTBFEstimator,
)
from .simulator import simulate, SimResult

__all__ = [
    "TrainConfig",
    "optimal_interval",
    "young_daly_interval",
    "overhead_fraction",
    "MTBFEstimator",
    "simulate",
    "SimResult",
]
