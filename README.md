# savepoint

Adaptive checkpoint cadence for large-model training. Picks the checkpoint interval that maximizes goodput under hardware failures, learns the failure rate online, and models asynchronous checkpointing where only a short snapshot blocks the training loop.

## Problem

Long training runs on large GPU clusters get interrupted. A node drops, an NCCL collective hangs, a host OOMs, a spot instance is reclaimed. Every interruption throws away the work done since the last durable checkpoint and costs time to requeue and reload. To bound that loss you checkpoint periodically, but checkpointing is not free: writing tens or hundreds of gigabytes of model and optimizer state stalls the loop.

That sets up a tradeoff. Checkpoint too often and you burn wallclock writing state. Checkpoint too rarely and each failure discards more work. The optimum depends on three quantities that operators rarely tune together:

- how often failures happen (the mean time between failures, MTBF),
- how expensive a checkpoint is (a full synchronous stall, or a short snapshot if writes are asynchronous),
- how expensive a restart is.

In practice teams pick a round number ("checkpoint every 30 minutes") and leave it. On a run with a 4 hour MTBF and a 2 minute synchronous checkpoint, that default leaves around 16 percent of wallclock on the floor.

## What this does

savepoint models a training run as a discrete-event process and answers two questions:

1. What checkpoint interval maximizes goodput (the fraction of wallclock spent on committed, useful work) for a given failure rate and checkpoint mechanism.
2. How much goodput does asynchronous checkpointing plus an online failure-rate estimate recover over a fixed naive cadence.

It provides:

- `optimal_interval(blocking_stall, mtbf)`: the first-order optimal interval, `sqrt(2 * blocking_stall * mtbf)` (Daly 2006). The key point is that the interval depends on the blocking stall, not the full write time, so asynchronous checkpointing (small snapshot stall) shifts the optimum to a much shorter interval.
- `MTBFEstimator`: an online estimator that learns the failure rate from observed interruptions, so the mean time between failures does not need to be known up front. It uses a running mean with a floor on the update weight, so it converges when failures are stationary and keeps tracking when the rate drifts.
- `simulate(...)`: a discrete-event Monte Carlo that advances one failure-free segment at a time and returns goodput, wasted fraction, failure count, and the interval actually applied. It models synchronous checkpointing (full stall, durable immediately) and asynchronous checkpointing (short snapshot stall, then an overlapped background flush, where a failure during the flush window falls back to the previous durable checkpoint).

The simulator is validated against the closed-form Daly overhead in the test suite, so the reported numbers are not an artifact of the event loop.

## Why it is interesting

Checkpoint-interval theory (Young 1974, Daly 2006) is classic, but it assumes a synchronous full-cost checkpoint and a known, fixed failure rate. Two things have changed for large-model training:

- Asynchronous checkpointing (snapshot to a staging buffer, flush in the background) makes the blocking cost tiny relative to the write. The optimal interval is set by that blocking cost, so async does not just make each checkpoint cheaper, it changes where the optimum is: you should checkpoint several times more often, which shrinks the work lost per failure. That interaction is exactly what a fixed "every 30 minutes" default misses.
- The failure rate is not known in advance and drifts over a run. An online estimator sidesteps the need to hand-tune the cadence per cluster.

savepoint puts these together into a small, checkable tool: an interval policy, an online rate estimator, and a validated goodput simulator, so an operator can plug in their real checkpoint cost, restart cost, and failure logs and read off the cadence and the goodput it buys.

## Architecture

FigJam board: https://www.figma.com/board/KcUUpuB28KrJfEJyDR9gNn

The diagram shows how the training cost model and the failure process feed the discrete-event simulator, how the cadence policy and online MTBF estimator form a loop around it (the simulator surfaces observed interruptions, the estimator updates the rate, the policy updates the interval), and how goodput flows out to the comparison chart.

Code-level flow of one simulated run:

```mermaid
graph TD
  A["Start segment: committed work durable, interval tau fixed"] --> B["Draw time to next failure (Poisson)"]
  B --> C{"Run finishes before failure?"}
  C -->|"yes"| D["Advance wallclock to final durable checkpoint, done"]
  C -->|"no"| E["Count checkpoints durable before failure"]
  E --> F["Commit that work, discard the rest, pay restart cost"]
  F --> G["Estimator observes segment length, updates MTBF and tau"]
  G --> A
```

## Results

![Before vs After](docs/before_after.png)

The metric is goodput: the percentage of wallclock spent on useful work that ends up committed by a durable checkpoint. The scenario is a 15 day training run with one interruption every 4 hours on average, a 600 second restart cost, a 120 second synchronous checkpoint write, and (for the asynchronous mechanism) a 3 second snapshot stall with a 120 second overlapped flush. Numbers are averaged over 400 Monte Carlo trials and are reproduced by `examples/demo.py`.

The left panel sweeps the checkpoint interval. Synchronous checkpointing peaks at about 84 percent goodput near a 30 minute interval; going more frequent collapses it because every checkpoint pays the full 120 second stall. Asynchronous checkpointing peaks at about 93 percent near a 5 minute interval, because the snapshot stall is cheap so you can checkpoint often and lose little work per failure. The two vertical lines mark the naive 30 minute default and the savepoint optimum.

The right panel is the headline comparison at matched conditions:

| Policy | Goodput | Wasted wallclock | Interval |
| --- | --- | --- | --- |
| Naive synchronous (every 30 min) | 84.1% | 15.9% | 1800 s |
| Daly-optimal synchronous | 84.0% | 16.0% | 1859 s |
| savepoint (async, adaptive) | 93.2% | 6.8% | 285 s |

Moving from the naive synchronous default to savepoint raises goodput from 84.1 to 93.2 percent, which cuts wasted wallclock from 15.9 to 6.8 percent, a 2.35x reduction. On a 15 day run that is about 1.4 days of cluster time recovered. Notably, the Daly-optimal synchronous interval barely helps (84.0 vs 84.1 percent): the 30 minute default is already close to the synchronous optimum, so the win comes from the asynchronous mechanism plus the shorter interval it enables, not from retuning a synchronous cadence.

savepoint reaches this without being told the failure rate. The estimator started from a deliberately wrong prior (guessing a 2 hour MTBF when the truth was 4 hours) and converged to a 285 second interval, close to the 294 second analytic optimum.

## Install and run

```
pip install -r requirements.txt
```

Run the tests (validates the simulator against the closed-form overhead):

```
python -m pytest tests/ -q
```

Reproduce the chart and the numbers above:

```
python examples/demo.py
```

Minimal usage:

```
python examples/quickstart.py
```

## Example output

From `python examples/demo.py`:

```
Policy                         goodput   wasted   failures  interval(s)
naive synchronous (30 min)       84.1%    15.9%    102.7       1800
Daly-optimal synchronous         84.0%    16.0%    102.8       1859
savepoint (async, adaptive)      93.2%     6.8%     92.5        285

Headline: goodput 84.1% -> 93.2% ; wasted compute 15.9% -> 6.8% (2.35x reduction)
```

Using the library directly:

```python
from savepoint import TrainConfig, optimal_interval, simulate

HOUR = 3600.0
async_cfg = TrainConfig.asynchronous(
    step_time=2.0, snapshot_stall=3.0, flush_time=120.0,
    restart_cost=600.0, mtbf=4 * HOUR,
)
tau = optimal_interval(async_cfg.blocking_stall, async_cfg.mtbf)
res = simulate(async_cfg, target_useful=10 * 24 * HOUR, trials=200, interval=tau)
print(tau, res.goodput_mean)   # about 294 s, about 0.93
```

## Notes and assumptions

- The failure process is Poisson (exponential inter-arrivals). A recorded failure trace can be supplied by passing `mtbf_fn` to `simulate` or by driving `MTBFEstimator` with real interval observations.
- The interval optimum is first order (Daly). It is accurate when the checkpoint interval is small relative to the MTBF, which holds in every scenario here; the simulator itself is exact for the modeled process.
- Goodput includes restart time as waste. The restart term (restart cost over MTBF) is a floor common to every policy, so the controllable gap between naive and savepoint is entirely checkpoint stall plus redone work, which drops from about 12 percent to about 2 percent.

## Reference

J. T. Daly, "A higher order estimate of the optimum checkpoint interval for restart dumps", Future Generation Computer Systems 22(3), 2006.
