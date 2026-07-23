"""Checkpoint-interval policies.

The interval is expressed in seconds of useful work between checkpoints (the
time the loop spends stepping, not counting the checkpoint stall itself).
"""

import math


def young_daly_interval(blocking_stall: float, mtbf: float) -> float:
    """First-order optimal checkpoint interval (Daly 2006).

    Minimizes the leading-order overhead b / tau + tau / (2 M), where b is the
    per-checkpoint blocking stall and M is the mean time between failures.

    Returns the interval tau = sqrt(2 b M) in seconds of useful work.
    """
    if blocking_stall <= 0:
        raise ValueError("blocking_stall must be positive")
    if mtbf <= 0:
        raise ValueError("mtbf must be positive")
    return math.sqrt(2.0 * blocking_stall * mtbf)


def optimal_interval(blocking_stall: float, mtbf: float) -> float:
    """Optimal interval for the cost model used here.

    The blocking stall b is what actually matters for interval selection: with
    asynchronous checkpointing b is the small snapshot stall, so the optimal
    interval shrinks (checkpoint more often, lose less work per failure) without
    paying a large stall each time. This is the same sqrt(2 b M) relationship as
    young_daly_interval, exposed under a name that reflects that b is the
    mechanism-dependent blocking cost, not the full write time.
    """
    return young_daly_interval(blocking_stall, mtbf)


def overhead_fraction(interval: float, blocking_stall: float, restart_cost: float,
                      mtbf: float) -> float:
    """First-order expected overhead fraction for a given interval.

    overhead = (checkpoint stall share) + (expected lost work share)
             + (expected restart share)
             = b / tau + tau / (2 M) + R / M

    Goodput is approximately 1 / (1 + overhead). This closed form is used to
    sanity-check the Monte Carlo simulator and to draw the analytic curve.
    """
    if interval <= 0:
        raise ValueError("interval must be positive")
    stall_share = blocking_stall / interval
    lost_share = interval / (2.0 * mtbf)
    restart_share = restart_cost / mtbf
    return stall_share + lost_share + restart_share


class MTBFEstimator:
    """Online estimator of the mean time between failures.

    Folds observed failure-free intervals into a running estimate and re-derives
    the checkpoint interval from it, so the mean time between failures does not
    have to be supplied up front. Starts from a prior for the first stretch of
    the run before any failure is seen.

    The update weight is alpha = max(1 / count, min_alpha). Early on this is the
    plain running mean, which converges to the true rate under stationary
    failures. The floor min_alpha caps the effective averaging window at
    1 / min_alpha samples, so the estimate keeps tracking a failure rate that
    drifts over the run (for example a cluster that gets flakier under load)
    instead of freezing. Exponential inter-arrivals are high variance, so a
    small floor (a window of tens of samples) trades a little lag for a stable
    cadence; because the goodput curve is flat near its optimum, a modest error
    in the estimate barely moves goodput.
    """

    def __init__(self, prior_mtbf: float, blocking_stall: float,
                 min_alpha: float = 0.05):
        if not (0.0 < min_alpha <= 1.0):
            raise ValueError("min_alpha must be in (0, 1]")
        self.blocking_stall = blocking_stall
        self.min_alpha = min_alpha
        self._estimate = float(prior_mtbf)
        self._count = 0

    def observe(self, failure_free_seconds: float) -> None:
        """Fold in one observed interval between failures (wallclock seconds)."""
        self._count += 1
        alpha = max(1.0 / self._count, self.min_alpha)
        self._estimate = (1.0 - alpha) * self._estimate + alpha * failure_free_seconds

    @property
    def mtbf(self) -> float:
        return self._estimate

    def interval(self) -> float:
        """Current recommended checkpoint interval from the latest estimate."""
        return optimal_interval(self.blocking_stall, self._estimate)
