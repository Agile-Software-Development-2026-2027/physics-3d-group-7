# Development Commands

| Action                                    | Command                                                                                                                                    | Makefile (if available) |
| :---------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------- | :---------------------- |
| **Run tests**                             | `uv run pytest`                                                                                                                            | `make test`             |
| **Run benchmarks**                        | `uv run apkit4d benchmark`                                                                                                                 |                         |
| **Run type checks**                       | `uv run ty check`                                                                                                                          | `make lint`             |
| **Run linter**                            | `uv run ruff check --fix`                                                                                                                  | `make lint`             |
| **Format code**                           | `uv run ruff format`                                                                                                                       | `make format`           |
| **Run all checks**                        | `uv run pre-commit run --all-files`                                                                                                        | `make check`            |
| **Build the documentation**               | `uv run --group docs sphinx-build -E -a -b html docs docs/_build/html`                                                                     | `make docs`             |
| **Serve and watch documentation locally** | `uv run --group docs sphinx-autobuild --host 127.0.0.1 --watch src --ignore 'docs/api/**' --ignore 'docs/_build/**' docs docs/_build/html` | `make docs-serve`       |
