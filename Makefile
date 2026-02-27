.PHONY: help install dev test lint format typecheck clean run app webcam

help:  ## Show this help message
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-15s\033[0m %s\n", $$1, $$2}'

install:  ## Install production dependencies
	uv sync --no-dev

dev:  ## Install all dependencies including dev
	uv sync

test:  ## Run tests with coverage
	uv run pytest

test-fast:  ## Run tests without coverage
	uv run pytest --no-cov -q

lint:  ## Run linter (ruff)
	uv run ruff check src tests
	uv run ruff format --check src tests

format:  ## Format code with ruff
	uv run ruff check --fix src tests
	uv run ruff format src tests

typecheck:  ## Run type checker (mypy)
	uv run mypy src

clean:  ## Remove build artifacts and cache
	rm -rf build/ dist/ *.egg-info/ .pytest_cache/ .mypy_cache/ .ruff_cache/ htmlcov/ .coverage
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true

app:  ## Launch Streamlit web interface
	uv run streamlit run src/ultralytics_vision/app.py

webcam:  ## Run webcam detection
	uv run python -m ultralytics_vision.cli webcam

run: app  ## Alias for 'make app'

all: format lint test  ## Run all checks (format, lint, test)
