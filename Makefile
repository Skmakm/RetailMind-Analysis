.PHONY: install run test lint format requirements

install:
	uv sync

run:
	uv run streamlit run app.py

test:
	uv run pytest -q

lint:
	uv run ruff check . && uv run ruff format --check .

format:
	uv run ruff check --fix . && uv run ruff format .

requirements:
	uv export --no-dev --no-hashes --no-header --format requirements-txt -o requirements.txt
