# Architecture Overview

This workshop repository demonstrates a simplified professional ML workflow:

`Engineer -> Git -> CI -> Training -> MLflow tracking`

## Runtime Flow

1. Configuration is loaded from `configs/default.yaml` with Hydra.
2. `src/train.py` builds the logistic regression pipeline.
3. Iris data is split with reproducible random state.
4. Model is trained and evaluated (accuracy, macro F1).
5. Metrics and parameters are optionally logged to MLflow.

## Design Principles

- Keep model setup in `src/models/` so model logic is isolated.
- Keep orchestration in `src/train.py` so the training process is clear.
- Keep user-friendly commands in `src/cli.py` for workshops.
- Keep quality checks in `tests/` for fast feedback.

## Workshop Extension Path

After baseline logistic regression, participants can implement:

- `src/models/knn.py`
- `src/models/random_forest.py`
- `src/models/svm.py`

Each new model should follow the same config-driven and testable structure.
