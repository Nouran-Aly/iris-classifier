from src.train import run_training


def test_training_pipeline_smoke() -> None:
    metrics = run_training(
        {
            "model": "logistic_regression",
            "random_state": 42,
            "test_size": 0.2,
            "enable_mlflow": False,
            "logistic_regression": {
                "c": 1.0,
                "max_iter": 200,
                "solver": "lbfgs",
                "multi_class": "auto",
            },
        }
    )

    assert 0.8 <= metrics["accuracy"] <= 1.0
    assert 0.8 <= metrics["macro_f1"] <= 1.0


def test_non_implemented_model_raises_clear_error() -> None:
    try:
        run_training({"model": "knn", "enable_mlflow": False})
        assert False, "Expected ValueError for non-implemented model"
    except ValueError as exc:
        assert "not implemented yet" in str(exc)
