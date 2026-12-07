"""Run folders: what a training run writes, so that any process (CLI, dashboard) can follow it.

::

    <run_dir>/
      run.yaml        model, dataset, hyperparameters (input of ``itaca-train train --resume``)
      status.json     state, progress, last metrics, error (rewritten atomically)
      log.txt         human-readable log
      metrics.jsonl   one JSON object per logged step: {"time", "step", "epoch", "phase", <metric>: value}
      checkpoints/    model checkpoints (last and best)
      eval.json       result of the last evaluation
      export/         exported models (ONNX) and what inference needs with them

States: ``running``, ``stopping``, ``done``, ``stopped``, ``failed``. ``SIGTERM``/``SIGINT`` ask the
run to stop: the trainer saves a checkpoint at the next step and the state becomes ``stopped``.
"""

from __future__ import annotations

import json
import logging
import math
import os
import signal
import time
import traceback
from pathlib import Path
from typing import Any

import yaml

STATUS_FILE, LOG_FILE, METRICS_FILE, RUN_FILE, EVAL_FILE = (
    "status.json", "log.txt", "metrics.jsonl", "run.yaml", "eval.json")
FINAL_STATES = {"done", "stopped", "failed"}

log = logging.getLogger("itaca_model_train")


class StopRequested(Exception):
    """Raised by :meth:`Run.check_stop` when a stop was requested."""


def _clean(value: Any) -> Any:
    """NaN/inf -> None, recursively: the files must be standard JSON (browsers reject NaN)."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_clean(v) for v in value]
    return value


def _write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(_clean(data), indent=1, default=float, allow_nan=False))
    os.replace(tmp, path)


def read_status(run_dir: str | Path) -> dict[str, Any]:
    return json.loads((Path(run_dir) / STATUS_FILE).read_text())


def read_metrics(run_dir: str | Path) -> list[dict[str, Any]]:
    path = Path(run_dir) / METRICS_FILE
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


class Run:
    """An open run folder, used by the trainer that writes it."""

    def __init__(self, run_dir: str | Path) -> None:
        self.dir = Path(run_dir).expanduser().resolve()
        self.dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints = self.dir / "checkpoints"
        self.checkpoints.mkdir(exist_ok=True)
        self.status: dict[str, Any] = {}
        self._stop = False
        self._handler: logging.Handler | None = None

    # ------------------------------------------------------------------ description
    def write_spec(self, model: str, dataset: str, config: dict[str, Any]) -> None:
        with open(self.dir / RUN_FILE, "w") as f:
            yaml.safe_dump({"model": model, "dataset": dataset, "config": config}, f, sort_keys=False)

    def read_spec(self) -> dict[str, Any]:
        path = self.dir / RUN_FILE
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: not a run folder")
        with open(path) as f:
            return yaml.safe_load(f)

    # ------------------------------------------------------------------ status
    def update(self, **fields: Any) -> None:
        self.status.update(fields, updated=time.time())
        _write_json_atomic(self.dir / STATUS_FILE, self.status)

    def progress(self, step: int, total: int, **fields: Any) -> None:
        self.update(step=step, total=total, progress=round(step / max(total, 1), 4), **fields)

    def metrics(self, phase: str, step: int, values: dict[str, float], **extra: Any) -> None:
        """Append a metrics record and show the values in ``status.json``."""
        record = _clean({"time": round(time.time(), 3), "step": step, "phase": phase, **extra, **values})
        with open(self.dir / METRICS_FILE, "a") as f:
            f.write(json.dumps(record, default=float, allow_nan=False) + "\n")
        last = dict(self.status.get("metrics", {}))
        last.update({f"{phase}/{k}": record[k] for k in values})
        self.update(metrics=last)

    def write_eval_result(self, result: dict[str, Any]) -> dict[str, Any]:
        _write_json_atomic(self.dir / EVAL_FILE, result)
        return result

    # ------------------------------------------------------------------ lifecycle
    def check_stop(self) -> None:
        """Call between steps: raises :class:`StopRequested` after SIGTERM/SIGINT."""
        if self._stop:
            raise StopRequested

    @property
    def stop_requested(self) -> bool:
        return self._stop

    def __enter__(self) -> Run:
        self._handler = logging.FileHandler(self.dir / LOG_FILE)
        self._handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        logging.getLogger().addHandler(self._handler)
        logging.getLogger().setLevel(logging.INFO)
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, self._on_signal)
        self.status = read_status(self.dir) if (self.dir / STATUS_FILE).exists() else {}
        self.status.pop("error", None)
        self.update(state="running", pid=os.getpid(), started=time.time(), finished=None)
        return self

    def _on_signal(self, signum: int, _frame: Any) -> None:
        log.info("received %s: stopping after the current step", signal.Signals(signum).name)
        self._stop = True
        self.update(state="stopping")

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: Any) -> bool:
        if exc_type is None:
            self.update(state="done", finished=time.time())
        elif issubclass(exc_type, StopRequested) or (self._stop and issubclass(exc_type, KeyboardInterrupt)):
            log.info("run stopped; resume with: itaca-train train --resume %s", self.dir)
            self.update(state="stopped", finished=time.time())
        else:
            log.error("run failed: %s", "".join(traceback.format_exception(exc_type, exc, tb)))
            self.update(state="failed", finished=time.time(), error=f"{exc_type.__name__}: {exc}")
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, signal.SIG_DFL)
        if self._handler is not None:
            logging.getLogger().removeHandler(self._handler)
            self._handler.close()
        return exc_type is not None and issubclass(exc_type, StopRequested)
