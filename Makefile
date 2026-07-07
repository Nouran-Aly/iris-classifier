install:
	pip install -r requirements.txt
lint:
	ruff check .
format:
	black .
train:
	python -m src.train
