from collections.abc import Mapping
from typing import Any

import hydra
import mlflow
from omegaconf import DictConfig, OmegaConf
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from src.models.factory import build_model_from_config


def _log_with_mlflow(
    cfg: dict[str, Any], metrics: dict[str, float], model_params: dict[str, Any]
) -> None:
    tracking_uri = str(cfg.get("mlflow_tracking_uri", "")).strip()
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)

    model_name = str(cfg.get("model", "logistic_regression"))
    experiment_name = str(cfg.get("experiment_name", "iris-workshop"))
    mlflow.set_experiment(experiment_name)

    params = {
        "model": model_name,
        "random_state": int(cfg.get("random_state", 42)),
        "test_size": float(cfg.get("test_size", 0.2)),
    }
    for key, value in model_params.items():
        params[f"{model_name}_{key}"] = value

    with mlflow.start_run(run_name=model_name):
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)


def run_training(cfg: Mapping[str, Any]) -> dict[str, float]:
    random_state = int(cfg.get("random_state", 42))
    test_size = float(cfg.get("test_size", 0.2))
    model, model_params = build_model_from_config(cfg)

    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "macro_f1": float(f1_score(y_test, y_pred, average="macro")),
    }

    if bool(cfg.get("enable_mlflow", True)):
        _log_with_mlflow(dict(cfg), metrics, model_params)

    return metrics


@hydra.main(version_base=None, config_path="../configs", config_name="default")
def main(cfg: DictConfig) -> None:
    cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    metrics = run_training(cfg_dict)
    print(f"Model: {cfg.model}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro F1: {metrics['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
