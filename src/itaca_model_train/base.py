"""The interface every trainable model implements, and the model registry.

A model is a :class:`TrainModel` subclass registered under the entry point group
``itaca_model_train.models`` (see ``pyproject.toml``). Adding a model means adding a class
and one entry point line; nothing else changes.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict

from itaca_model_train.dataset import Dataset
from itaca_model_train.run import Run

ENTRY_POINT_GROUP = "itaca_model_train.models"


class TrainConfig(BaseModel):
    """Base of the hyperparameters of a model. Fields need a default, a description and bounds:
    the JSON schema (``itaca-train schema <model>``) is what the dashboard renders as a form."""

    model_config = ConfigDict(extra="forbid")


class TrainModel(ABC):
    """One trainable model.

    Subclasses set :attr:`name`, :attr:`task`, :attr:`description` and :attr:`Config`, and
    implement :meth:`train`, :meth:`evaluate` and :meth:`export`. :meth:`prepare` builds the
    model's derived data in the dataset cache (it must be idempotent; :meth:`train` calls it).
    """

    name: ClassVar[str]
    task: ClassVar[str]  #: "detection" or "pose"
    description: ClassVar[str]
    Config: ClassVar[type[TrainConfig]]

    def prepare(self, dataset: Dataset, config: TrainConfig) -> None:  # noqa: B027 (optional step)
        """Derive model-specific data from the dataset (default: nothing to do)."""

    @abstractmethod
    def train(self, dataset: Dataset, config: TrainConfig, run: Run, resume: bool) -> None:
        """Train into ``run`` (checkpoints, metrics, status). With ``resume``, continue from the
        last checkpoint of the run. Must call ``run.check_stop()`` regularly."""

    @abstractmethod
    def evaluate(self, dataset: Dataset, run: Run, split: str) -> dict[str, Any]:
        """Evaluate the best checkpoint of ``run`` on ``split``; return JSON-serializable metrics."""

    @abstractmethod
    def export(self, run: Run) -> Path:
        """Export the best checkpoint to ONNX under ``<run>/export/``; return the folder."""


def available_models() -> dict[str, type[TrainModel]]:
    """Registered models by name."""
    return {ep.name: ep.load() for ep in entry_points(group=ENTRY_POINT_GROUP)}


def get_model(name: str) -> TrainModel:
    models = available_models()
    if name not in models:
        raise KeyError(f"unknown model {name!r}; available: {', '.join(sorted(models))}")
    return models[name]()
