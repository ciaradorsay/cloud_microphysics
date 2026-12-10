## Setting up

```
# Install poetry
pipx install poetry

# Make, activate virtual environment using the `pyproject.toml`
poetry env activate

# Set up environment
poetry lock
poetry install

# Linting
pipx install pre-commit
pre-commit install

# Run
poetry run python -m src.main
```
