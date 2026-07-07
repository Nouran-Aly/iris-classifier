# Contributing

Use `experiment/<model>` branches and open merge requests.

## Local Workflow

```bash
pip install -r requirements.txt
ruff check .
black .
pytest -q
python -m src.train
```

## Expectations

- Keep model implementation in `src/models/`.
- Keep training orchestration in `src/train.py`.
- Add or update tests in `tests/` for each behavior change.
- Keep docs updated when adding new model capabilities.
