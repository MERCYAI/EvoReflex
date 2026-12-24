"""S1 diagnostics live beside the training receipt, outside Orbax retention."""
from __future__ import annotations

import logging
from pathlib import Path
import time

from tensorboard.compat.proto.event_pb2 import Event, SessionLog
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.summary.writer.event_file_writer import EventFileWriter

from ..v3.contracts import digest, freeze, read
from .open_loop import INTERVAL, OpenLoop


class S1Monitor:
    def __init__(self, directory, source, plan):
        self.directory = Path(directory) / "open_loop"
        self.source, self.plan = source, plan
        self.logdir = str(Path(directory) / "tensorboard")
        self.writer = EventFileWriter(self.logdir)
        self.evaluate = None
        self.latest = {}

    def close(self):
        self.writer.close()

    def _write(self, step, group, metrics):
        values = [Summary.Value(tag=f"{group}/{name}", simple_value=float(value))
                  for name, value in metrics.items()]
        self.writer.add_event(Event(wall_time=time.time(), step=step, summary=Summary(value=values)))
        self.writer.flush()

    def start(self, step, config, state, param_sharding, data_sharding):
        self.schedule = config.lr_schedule.create()
        self.config = config
        self.shardings = param_sharding, data_sharding
        # Drop orphaned steps, retaining the last training interval even when
        # a crash interrupted open-loop prediction after the Orbax save.
        self.writer.add_event(Event(wall_time=time.time(), step=step + 1,
                                    session_log=SessionLog(status=SessionLog.START)))
        if step and step % INTERVAL == 0:
            self.checkpoint(step, state, restored=True)

    def train(self, step, means, count):
        values = {name: float(value) for name, value in means.items()}
        values["learning_rate"] = float(self.schedule(step - 1))
        values.setdefault("total_loss", values["loss"] + values["ewc_weighted"])
        if "autonomy_updates" in values:
            # Other batches contribute a placeholder zero to the raw interval mean.
            rate = values["autonomy_updates"]
            values["autonomy_updates"] = round(rate * count)
            bce = values.pop("autonomy_bce")
            if rate:
                values["autonomy_bce"] = bce / rate
        self.latest = values
        self._write(step, "train", values)

    def _path(self, step):
        return self.directory / f"step_{step:06d}.json"

    def checkpoint(self, step, state, *, restored=False):
        if step <= 0 or step % INTERVAL:
            return
        path = self._path(step)
        if restored and path.exists():
            record = read(path)
            if record["completed_steps"] != step or record["windows_hash"] != digest(self.plan):
                raise ValueError("S1 open-loop record does not match the restored step and windows")
            # JSON is published before its single Summary event. Recover only
            # the missing event if interrupted between publication and flush.
            from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
            events = EventAccumulator(self.logdir).Reload()
            if "open_loop/mae" in events.Tags()["scalars"] and any(
                    event.step == step for event in events.Scalars("open_loop/mae")):
                return
        else:
            if self.evaluate is None:
                self.evaluate = OpenLoop(self.source, self.plan, self.config, state.model_def, *self.shardings)
            result = self.evaluate(state.params)
            record = freeze(path, dict(completed_steps=step, checkpoint_index=step - 1,
                                       train=self.latest, **result))
        self._write(step, "open_loop", record["metrics"])
        logging.info("S1 open-loop at %d updates (%d windows): %s", step, record["window_count"], record["metrics"])
