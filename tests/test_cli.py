import json

from itaca_model_train.base import available_models
from itaca_model_train.cli import main


def test_models_registered():
    models = available_models()
    assert set(models) == {"yolo26", "fcos", "zebra_pose"}
    assert {m.task for m in models.values()} == {"detection", "pose"}


def test_schema_and_models(capsys):
    assert main(["models", "--json"]) == 0
    assert {m["name"] for m in json.loads(capsys.readouterr().out)} == {"yolo26", "fcos", "zebra_pose"}
    for name in ("yolo26", "fcos", "zebra_pose"):
        assert main(["schema", name]) == 0
        schema = json.loads(capsys.readouterr().out)
        assert all("description" in p for p in schema["properties"].values()), name


def test_inspect(mini_dataset, capsys):
    assert main(["inspect", str(mini_dataset)]) == 0
    assert json.loads(capsys.readouterr().out)["classes"] == {"1": "cube"}


def test_train_refuses_used_run_dir(mini_dataset, tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "run.yaml").write_text("model: fcos\n")
    try:
        main(["train", "fcos", "--dataset", str(mini_dataset), "--run-dir", str(run_dir)])
    except SystemExit as exc:
        assert "--resume" in str(exc)
    else:
        raise AssertionError("expected SystemExit")
