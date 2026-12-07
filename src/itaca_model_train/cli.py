"""``itaca-train``: train, evaluate and export models on itaca_data_gen datasets.

::

    itaca-train models                                    list the models
    itaca-train schema yolo26                             JSON schema of a model's hyperparameters
    itaca-train inspect DATASET                           check a dataset and print its summary
    itaca-train prepare zebra_pose --dataset DATASET      build derived data (also done by train)
    itaca-train train yolo26 --dataset DATASET --run-dir runs/a [--config c.yaml] [--set epochs=5 ...]
    itaca-train train --resume runs/a                     continue a stopped or failed run
    itaca-train eval runs/a [--split val_pbr]             evaluate the best checkpoint
    itaca-train export runs/a                             ONNX export into runs/a/export/
    itaca-train status runs/a

``train`` writes the run folder described in :mod:`itaca_model_train.run`, evaluates the best
checkpoint on the validation split at the end, and exits with 0 (done), 3 (stopped by SIGTERM or
SIGINT) or 1 (failed).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import yaml

from itaca_model_train.base import TrainModel, available_models, get_model
from itaca_model_train.dataset import Dataset
from itaca_model_train.run import RUN_FILE, Run, read_status

EXIT_DONE, EXIT_FAILED, EXIT_STOPPED = 0, 1, 3


def _parse_sets(items: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"--set expects key=value, got {item!r}")
        out[key.strip()] = yaml.safe_load(value)
    return out


def _config(model: TrainModel, config_file: str | None, sets: list[str]):
    data = {}
    if config_file:
        with open(config_file) as f:
            data = yaml.safe_load(f) or {}
    data.update(_parse_sets(sets))
    return model.Config.model_validate(data)


def cmd_models(args: argparse.Namespace) -> int:
    models = [{"name": name, "task": cls.task, "description": cls.description}
              for name, cls in sorted(available_models().items())]
    if args.json:
        print(json.dumps(models, indent=1))
    else:
        for m in models:
            print(f"{m['name']:12s} {m['task']:10s} {m['description']}")
    return 0


def cmd_schema(args: argparse.Namespace) -> int:
    print(json.dumps(get_model(args.model).Config.model_json_schema(), indent=1))
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    ds = Dataset(args.dataset)
    print(json.dumps({"path": str(ds.path), "name": ds.name, "classes": ds.classes, "splits": ds.info.get("splits"),
                      "masks": ds.has_masks}, indent=1))
    return 0


def cmd_prepare(args: argparse.Namespace) -> int:
    model = get_model(args.model)
    model.prepare(Dataset(args.dataset), _config(model, args.config, args.set))
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    if args.resume:
        run = Run(args.resume)
        spec = run.read_spec()
        model, dataset = get_model(spec["model"]), Dataset(spec["dataset"])
        config = model.Config.model_validate(spec["config"])
    else:
        if not (args.model and args.dataset and args.run_dir):
            raise SystemExit("train needs MODEL, --dataset and --run-dir (or --resume RUN_DIR)")
        model, dataset = get_model(args.model), Dataset(args.dataset)
        config = _config(model, args.config, args.set)
        if (Path(args.run_dir) / RUN_FILE).exists():
            raise SystemExit(f"{args.run_dir} already holds a run: use --resume {args.run_dir} or another folder")
        run = Run(args.run_dir)
        run.write_spec(model.name, str(dataset.path), config.model_dump(mode="json"))
    with run:
        run.update(model=model.name, dataset=str(dataset.path), phase="prepare")
        model.prepare(dataset, config)
        run.update(phase="train")
        model.train(dataset, config, run, resume=bool(args.resume))
        run.check_stop()
        run.update(phase="eval")
        run.metrics("eval", run.status.get("step", 0), _numbers(run.write_eval_result(
            model.evaluate(dataset, run, dataset.val_split))))
    state = run.status["state"]
    return {"done": EXIT_DONE, "stopped": EXIT_STOPPED}.get(state, EXIT_FAILED)


def _numbers(result: dict[str, Any]) -> dict[str, float]:
    return {k: v for k, v in result.items() if isinstance(v, int | float) and not isinstance(v, bool)}


def cmd_eval(args: argparse.Namespace) -> int:
    run = Run(args.run_dir)
    spec = run.read_spec()
    model, dataset = get_model(spec["model"]), Dataset(spec["dataset"])
    result = model.evaluate(dataset, run, args.split or dataset.val_split)
    run.write_eval_result(result)
    print(json.dumps(result, indent=1))
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    run = Run(args.run_dir)
    print(get_model(run.read_spec()["model"]).export(run))
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    print(json.dumps(read_status(args.run_dir), indent=1))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="itaca-train", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("models", help="list the models")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_models)
    p = sub.add_parser("schema", help="JSON schema of a model's hyperparameters")
    p.add_argument("model")
    p.set_defaults(func=cmd_schema)
    p = sub.add_parser("inspect", help="check a dataset and print its summary")
    p.add_argument("dataset")
    p.set_defaults(func=cmd_inspect)
    for name, func, help_ in (("prepare", cmd_prepare, "build a model's derived data"),
                              ("train", cmd_train, "train a model")):
        p = sub.add_parser(name, help=help_)
        p.add_argument("model", nargs="?" if name == "train" else None)
        p.add_argument("--dataset", required=name == "prepare", help="dataset folder (with dataset_info.json)")
        p.add_argument("--config", help="YAML file of hyperparameters")
        p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="hyperparameter (repeat)")
        p.set_defaults(func=func)
        if name == "train":
            p.add_argument("--run-dir", help="new run folder")
            p.add_argument("--resume", metavar="RUN_DIR", help="continue this run")
    p = sub.add_parser("eval", help="evaluate a run's best checkpoint")
    p.add_argument("run_dir")
    p.add_argument("--split", help="dataset split (default: val_pbr, or train_pbr without validation split)")
    p.set_defaults(func=cmd_eval)
    p = sub.add_parser("export", help="export a run to ONNX")
    p.add_argument("run_dir")
    p.set_defaults(func=cmd_export)
    p = sub.add_parser("status", help="print a run's status.json")
    p.add_argument("run_dir")
    p.set_defaults(func=cmd_status)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
