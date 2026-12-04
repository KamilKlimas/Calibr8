.PHONY: lint format typecheck test test-all build golden dataset-cs2 dataset-valorant train evaluate

lint:
	uv run ruff check .

format:
	uv run ruff format .

typecheck:
	uv run pyright

test:
	uv run pytest tests/unit

test-all:
	uv run pytest tests

build:
	uv build

golden:
	uv run python -m tests.probes.probe_parse_demo_golden

dataset-cs2:
	uv run winprob build-dataset --game cs2

dataset-valorant:
	uv run winprob build-dataset --game valorant

train:
	uv run winprob train

evaluate:
	uv run winprob evaluate-oof
