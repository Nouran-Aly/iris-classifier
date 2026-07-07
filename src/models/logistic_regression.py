from dataclasses import dataclass

from sklearn.linear_model import LogisticRegression as SklearnLogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class LogisticRegressionConfig:
    c: float = 1.0
    max_iter: int = 200
    solver: str = "lbfgs"
    multi_class: str = "auto"


def build_model(config: LogisticRegressionConfig | None = None) -> Pipeline:
    cfg = config or LogisticRegressionConfig()

    if cfg.c <= 0:
        raise ValueError("Parameter c must be greater than 0.")
    if cfg.max_iter < 1:
        raise ValueError("Parameter max_iter must be at least 1.")

    classifier = SklearnLogisticRegression(
        C=cfg.c,
        max_iter=cfg.max_iter,
        solver=cfg.solver,
    )

    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("classifier", classifier),
        ],
        memory=None,
    )
