"""End-to-end demo: compare checkpoint-cadence policies and generate the chart.

Run:
    python examples/demo.py

Simulates a long training run under a Poisson failure process and compares:

  1. Naive fixed-interval synchronous checkpointing (a common default: stall for
     the full checkpoint write every 30 minutes).
  2. Daly-optimal synchronous checkpointing (optimal interval for the synchronous
     write cost).
  3. savepoint: asynchronous checkpointing with an online-estimated failure rate
     driving the cadence (the mean time between failures is not given up front).

Writes docs/before_after.png and docs/metrics.json with numbers from the run.
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from savepoint import (
    TrainConfig,
    optimal_interval,
    simulate,
    MTBFEstimator,
)

HOUR = 3600.0
DAY = 24 * HOUR

# Training run: a large model on a big cluster. Times in seconds.
STEP_TIME = 2.0             # wallclock per optimizer step (descriptive)
MTBF = 4 * HOUR            # one interruption every 4 hours on average
RESTART = 600.0            # requeue + reload after a failure
SYNC_CKPT = 120.0         # blocking write for synchronous checkpointing
SNAPSHOT = 3.0            # async snapshot stall (copy to staging buffer)
FLUSH = 120.0            # async background flush to durable storage
TARGET = 15 * DAY        # useful compute to finish
NAIVE_INTERVAL = 1800.0  # the common "checkpoint every 30 minutes" default

HEADLINE_TRIALS = 400
SWEEP_TRIALS = 150


def pct(x):
    return 100.0 * x


def run_policies():
    sync = TrainConfig.synchronous(STEP_TIME, SYNC_CKPT, RESTART, MTBF)
    async_cfg = TrainConfig.asynchronous(STEP_TIME, SNAPSHOT, FLUSH, RESTART, MTBF)

    print("Simulating policies (target = %.0f days of useful compute)..." % (TARGET / DAY))
    sys.stdout.flush()

    naive = simulate(sync, TARGET, trials=HEADLINE_TRIALS,
                     interval=NAIVE_INTERVAL, seed=100)
    print("  naive synchronous done"); sys.stdout.flush()

    daly = simulate(sync, TARGET, trials=HEADLINE_TRIALS,
                    interval=optimal_interval(sync.blocking_stall, sync.mtbf), seed=100)
    print("  Daly synchronous done"); sys.stdout.flush()

    # savepoint: async checkpointing, online estimator with a deliberately wrong
    # prior (guessing 2 hours when the truth is 4) to show it learns the rate.
    def estimator_factory():
        return MTBFEstimator(prior_mtbf=2 * HOUR, blocking_stall=async_cfg.blocking_stall,
                             min_alpha=0.05)

    savepoint = simulate(async_cfg, TARGET, trials=HEADLINE_TRIALS,
                         estimator_factory=estimator_factory, seed=100)
    print("  savepoint async-adaptive done"); sys.stdout.flush()

    return {
        "naive_sync": naive,
        "daly_sync": daly,
        "savepoint": savepoint,
    }


def sweep_curves():
    sync = TrainConfig.synchronous(STEP_TIME, SYNC_CKPT, RESTART, MTBF)
    async_cfg = TrainConfig.asynchronous(STEP_TIME, SNAPSHOT, FLUSH, RESTART, MTBF)
    intervals = np.geomspace(60.0, 7200.0, 22)

    sync_gp, async_gp = [], []
    for i, tau in enumerate(intervals):
        s = simulate(sync, TARGET, trials=SWEEP_TRIALS, interval=float(tau), seed=200)
        a = simulate(async_cfg, TARGET, trials=SWEEP_TRIALS, interval=float(tau), seed=200)
        sync_gp.append(s.goodput_mean)
        async_gp.append(a.goodput_mean)
        print("  sweep %2d/%d  tau=%6.0fs  sync=%.3f  async=%.3f"
              % (i + 1, len(intervals), tau, s.goodput_mean, a.goodput_mean))
        sys.stdout.flush()
    return intervals, np.array(sync_gp), np.array(async_gp)


def make_chart(policies, intervals, sync_gp, async_gp):
    os.makedirs("docs", exist_ok=True)
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(13, 5.2))

    # Left: goodput vs checkpoint interval.
    axL.plot(intervals / 60.0, pct(sync_gp), "o-", color="#b0492b",
             label="synchronous checkpointing")
    axL.plot(intervals / 60.0, pct(async_gp), "s-", color="#2b6fb0",
             label="asynchronous checkpointing")

    sync_opt = optimal_interval(SYNC_CKPT, MTBF) / 60.0
    async_opt = optimal_interval(SNAPSHOT, MTBF) / 60.0
    axL.axvline(NAIVE_INTERVAL / 60.0, color="#888888", linestyle=":",
                label="naive 30 min default")
    axL.axvline(async_opt, color="#2b6fb0", linestyle="--", alpha=0.6,
                label="savepoint optimum")

    axL.set_xscale("log")
    axL.set_xlabel("Checkpoint interval (minutes of useful work)")
    axL.set_ylabel("Goodput (percent of wallclock on committed work)")
    axL.set_title("Goodput vs checkpoint interval\nMTBF 4 h, sync write 120 s, async snapshot 3 s")
    axL.grid(True, which="both", alpha=0.25)
    axL.legend(fontsize=8, loc="lower center")

    # Right: wasted-compute bars for the three policies.
    names = ["Naive sync\n(30 min)", "Daly-optimal\nsync", "savepoint\n(async, adaptive)"]
    order = ["naive_sync", "daly_sync", "savepoint"]
    wasted = [pct(1.0 - policies[k].goodput_mean) for k in order]
    colors = ["#b0492b", "#c8862a", "#2b6fb0"]
    bars = axR.bar(names, wasted, color=colors, width=0.6)
    for b, w, k in zip(bars, wasted, order):
        gp = pct(policies[k].goodput_mean)
        axR.text(b.get_x() + b.get_width() / 2, w + 0.25,
                 "%.1f%% wasted\n%.1f%% goodput" % (w, gp),
                 ha="center", va="bottom", fontsize=9)
    axR.set_ylabel("Wasted wallclock (percent)")
    axR.set_ylim(0, max(wasted) * 1.35)
    axR.set_title("Wasted compute under failures\n15-day run, one interruption every 4 h")
    axR.grid(True, axis="y", alpha=0.25)

    fig.suptitle("savepoint: adaptive checkpoint cadence for training goodput",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig("docs/before_after.png", dpi=130)
    print("Wrote docs/before_after.png")
    sys.stdout.flush()


def main():
    policies = run_policies()
    intervals, sync_gp, async_gp = sweep_curves()
    make_chart(policies, intervals, sync_gp, async_gp)

    baseline = policies["naive_sync"]
    best = policies["savepoint"]
    reduction = (1 - baseline.goodput_mean) / (1 - best.goodput_mean)

    print()
    print("Policy                         goodput   wasted   failures  interval(s)")
    for name, key in [("naive synchronous (30 min)", "naive_sync"),
                      ("Daly-optimal synchronous", "daly_sync"),
                      ("savepoint (async, adaptive)", "savepoint")]:
        r = policies[key]
        print("%-30s  %5.1f%%   %5.1f%%   %6.1f    %7.0f"
              % (name, pct(r.goodput_mean), pct(1 - r.goodput_mean),
                 r.failures_mean, r.interval_used_mean))
    print()
    print("Headline: goodput %.1f%% -> %.1f%% ; wasted compute %.1f%% -> %.1f%% (%.2fx reduction)"
          % (pct(baseline.goodput_mean), pct(best.goodput_mean),
             pct(1 - baseline.goodput_mean), pct(1 - best.goodput_mean), reduction))

    metrics = {
        "scenario": {
            "target_days": TARGET / DAY,
            "mtbf_hours": MTBF / HOUR,
            "restart_s": RESTART,
            "sync_ckpt_s": SYNC_CKPT,
            "async_snapshot_s": SNAPSHOT,
            "async_flush_s": FLUSH,
            "naive_interval_s": NAIVE_INTERVAL,
            "trials": HEADLINE_TRIALS,
        },
        "policies": {
            k: {
                "goodput": policies[k].goodput_mean,
                "goodput_std": policies[k].goodput_std,
                "wasted": 1 - policies[k].goodput_mean,
                "failures_mean": policies[k].failures_mean,
                "interval_used_s": policies[k].interval_used_mean,
            } for k in policies
        },
        "headline": {
            "baseline_goodput": baseline.goodput_mean,
            "savepoint_goodput": best.goodput_mean,
            "baseline_wasted": 1 - baseline.goodput_mean,
            "savepoint_wasted": 1 - best.goodput_mean,
            "wasted_reduction_factor": reduction,
            "goodput_gain_points": pct(best.goodput_mean - baseline.goodput_mean),
        },
    }
    with open("docs/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("Wrote docs/metrics.json")


if __name__ == "__main__":
    main()
