.PHONY: setup test lint format check pre-commit pre-push docs docs-serve

setup:
	uv sync
	uv run pre-commit install --hook-type pre-commit --hook-type pre-push

test:
	uv run pytest

lint:
	uv run ruff check --fix
	uv run ty check

format:
	uv run ruff format

pre-commit:
	uv run pre-commit run --all-files

pre-push:
	uv run pre-commit run --hook-stage pre-push --all-files

gui:
	uv run apkit4d gui

cli:
	uv run apkit4d

docs:
	uv run --group docs sphinx-build -E -a -b html docs docs/_build/html

docs-serve:
	uv run --group docs sphinx-autobuild --host 127.0.0.1 --watch src --ignore 'docs/api/**' --ignore 'docs/_build/**' docs docs/_build/html

check: lint test

