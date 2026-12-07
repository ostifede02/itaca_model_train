import os
import signal

import pytest

from itaca_model_train.run import Run, StopRequested, read_metrics, read_status


def test_run_lifecycle(tmp_path):
    with Run(tmp_path / "r") as run:
        run.progress(5, 10, epoch=1)
        run.metrics("val", 1, {"mAP50": 0.5, "nan": float("nan")}, epoch=1)
    status = read_status(tmp_path / "r")
    assert status["state"] == "done" and status["progress"] == 0.5
    assert status["metrics"] == {"val/mAP50": 0.5, "val/nan": None}
    assert read_metrics(tmp_path / "r")[0]["mAP50"] == 0.5
    run.write_eval_result({"a": {"b": [float("nan"), 1.0]}})
    assert "NaN" not in (tmp_path / "r" / "eval.json").read_text()
    assert (tmp_path / "r" / "log.txt").exists()


def test_stop_by_signal(tmp_path):
    with Run(tmp_path / "r") as run:
        os.kill(os.getpid(), signal.SIGTERM)
        assert run.stop_requested
        run.check_stop()
        pytest.fail("check_stop did not raise")
    assert read_status(tmp_path / "r")["state"] == "stopped"
    assert signal.getsignal(signal.SIGTERM) == signal.SIG_DFL


def test_failure_recorded(tmp_path):
    with pytest.raises(ValueError), Run(tmp_path / "r"):
        raise ValueError("boom")
    status = read_status(tmp_path / "r")
    assert status["state"] == "failed" and status["error"] == "ValueError: boom"
    assert StopRequested  # exported
