import typer

from src.train import run_training

app = typer.Typer(help="Iris workshop CLI")


@app.command()
def train(
    model: str = typer.Option("logistic_regression", help="Model to train"),
    test_size: float = typer.Option(0.2, min=0.05, max=0.5),
    random_state: int = typer.Option(42),
    c: float = typer.Option(1.0, min=0.0001, help="Logistic regression C value"),
    max_iter: int = typer.Option(200, min=1, help="Logistic max iterations"),
    disable_mlflow: bool = typer.Option(False, help="Disable MLflow logging"),
) -> None:
    cfg = {
        "model": model,
        "test_size": test_size,
        "random_state": random_state,
        "enable_mlflow": not disable_mlflow,
        "logistic_regression": {
            "c": c,
            "max_iter": max_iter,
        },
    }
    metrics = run_training(cfg)
    typer.echo(f"Model: {model}")
    typer.echo(f"Accuracy: {metrics['accuracy']:.4f}")
    typer.echo(f"Macro F1: {metrics['macro_f1']:.4f}")


if __name__ == "__main__":
    app()
