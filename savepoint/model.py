"""Training-run cost model.

All times are in seconds and refer to wallclock unless noted. "Useful work" is
compute that ends up committed by a durable checkpoint; work lost to a failure
before it is checkpointed does not count as useful.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class TrainConfig:
    """Parameters of a training run and its checkpointing mechanism.

    The distinction between synchronous and asynchronous checkpointing is
    captured by two fields:

      blocking_stall  wallclock the training loop is paused for each checkpoint.
                      For synchronous checkpointing this is the full write time.
                      For asynchronous checkpointing this is only the snapshot
                      (copy weights to a staging buffer) time.
      flush_time      wallclock after the snapshot until the checkpoint is
                      durable on storage. For synchronous checkpointing this is
                      zero (durable as soon as the stall ends). For asynchronous
                      checkpointing this is the overlapped background write; a
                      failure during the flush window falls back to the previous
                      durable checkpoint.
    """

    step_time: float          # wallclock per training step
    blocking_stall: float     # loop pause per checkpoint
    flush_time: float         # extra time until checkpoint is durable (async)
    restart_cost: float       # requeue + reload after a failure
    mtbf: float               # mean wallclock between failures

    @staticmethod
    def synchronous(step_time, ckpt_cost, restart_cost, mtbf):
        """A run that stalls for the full checkpoint write each time."""
        return TrainConfig(
            step_time=step_time,
            blocking_stall=ckpt_cost,
            flush_time=0.0,
            restart_cost=restart_cost,
            mtbf=mtbf,
        )

    @staticmethod
    def asynchronous(step_time, snapshot_stall, flush_time, restart_cost, mtbf):
        """A run that only stalls for a snapshot, then flushes in the background."""
        return TrainConfig(
            step_time=step_time,
            blocking_stall=snapshot_stall,
            flush_time=flush_time,
            restart_cost=restart_cost,
            mtbf=mtbf,
        )
