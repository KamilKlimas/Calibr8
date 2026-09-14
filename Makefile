.PHONY: lint test build golden

lint:
	uv run ruff check .

test:
	uv run pytest tests

build:
	uv build

golden:
	uv run python -m tests.probes.probe_parse_demo_golden
