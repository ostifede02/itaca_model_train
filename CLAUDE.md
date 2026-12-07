# itaca_model_train

Training/eval/ONNX export of yolo26, fcos and zebra_pose on itaca_data_gen datasets (`itaca-train`).

- Env: `conda activate itaca_model_train` (environment.yml); C++ changes need `pip install --no-deps --no-build-isolation -e .`
- Check: `ruff check . && pytest`; smoke: `ITACA_TEST_DATASET=<dataset> pytest -m smoke`
- The only input is the dataset contract (itaca_data_gen `docs/dataset_format.md`, read via `dataset.py`); never import
  itaca_data_gen or itacavision, never write into a dataset folder (derived data goes to `Dataset.cache_dir`).
- A model = a `TrainModel` subclass + an entry point in pyproject.toml; models must not depend on each other's internals
  (shared code lives in `dataset.py`, `run.py`, `inference.py`, `camera.py`).
- zebra_pose is a port: keep numerical behaviour identical to the original (the imgaug replacement is tested against
  imgaug in `tests/test_color_aug_imgaug.py`); keep LICENSE/NOTICE attribution.
- Run folders (`run.py`) are the interface to the dashboard: keep status.json/metrics.jsonl fields backward compatible.
- numpy 2, no imgaug, no bop_toolkit; pin new dependencies in both environment.yml and pyproject.toml.
