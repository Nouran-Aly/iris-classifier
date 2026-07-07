from collections.abc import Mapping
from typing import Any, Callable

from omegaconf import DictConfig, OmegaConf
from sklearn.pipeline import Pipeline

from src.models.logistic_regression import (
    LogisticRegressionConfig,
    build_model as build_logistic_regression_model,
)


def as_dict(data: Any) -> dict[str, Any]:
    if isinstance(data, DictConfig):
        return OmegaConf.to_container(data, resolve=True)  # type: ignore[return-value]
    if isinstance(data, Mapping):
        return dict(data)
    return {}


def _build_logistic_regression(
    cfg: Mapping[str, Any],
) -> tuple[Pipeline, dict[str, Any]]:
    section = as_dict(cfg.get("logistic_regression", {}))
    params = {
        "c": float(section.get("c", 1.0)),
        "max_iter": int(section.get("max_iter", 200)),
        "solver": str(section.get("solver", "lbfgs")),
        "multi_class": str(section.get("multi_class", "auto")),
    }
    model = build_logistic_regression_model(
        LogisticRegressionConfig(
            c=params["c"],
            max_iter=params["max_iter"],
            solver=params["solver"],
            multi_class=params["multi_class"],
        )
    )
    return model, params


# Add new entries here to enable more models in just a few lines.
MODEL_BUILDERS: dict[
    str, Callable[[Mapping[str, Any]], tuple[Pipeline, dict[str, Any]]]
] = {
    "logistic_regression": _build_logistic_regression,
    
}


def build_model_from_config(cfg: Mapping[str, Any]) -> tuple[Pipeline, dict[str, Any]]:
    model_name = str(cfg.get("model", "logistic_regression"))
    builder = MODEL_BUILDERS.get(model_name)
    if builder is None:
        available = ", ".join(MODEL_BUILDERS.keys())
        raise ValueError(
            f"Model '{model_name}' is not implemented yet. Currently available: {available}."
        )
    return builder(cfg)
