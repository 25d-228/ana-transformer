"""Resolve the recorded optimizer settings for each model and task."""

import json
from importlib.resources import files

from anatransformer.config import TrainingConfig


def training_config(task, model_name: str) -> TrainingConfig:
    """Start with the task recipe, then apply recorded per-model differences."""
    config = task.training_config()
    path = files("anatransformer").joinpath("recipes.json")
    if not path.is_file():
        return config
    values = json.loads(path.read_text(encoding="utf-8"))
    overrides = dict(values.get(f"{task.name}/{model_name}", {}))
    if "adam_betas" in overrides:
        overrides["adam_betas"] = tuple(overrides["adam_betas"])
    return config.with_overrides(**overrides)
