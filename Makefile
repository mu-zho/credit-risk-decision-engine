.PHONY: install lint test ingest validate features train drift fairness api dashboard docker-build docker-run compose-up

install:
	uv sync --extra dev

lint:
	uv run ruff check src tests app

test:
	uv run pytest -v

ingest:
	uv run python -m src.data.ingest --delete-csv

validate:
	uv run python -m src.data.validate

features:
	uv run python -m src.features.build_features

train:
	uv run python -m src.models.train

drift:
	uv run python -m src.monitoring.drift_report --simulate-stress

fairness:
	uv run python -m src.monitoring.fairness_audit

api:
	uv run uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

dashboard:
	uv run streamlit run app/dashboard.py

docker-build:
	docker build -t credit-risk-decision-engine .

docker-run:
	docker run --rm -p 8000:8000 -v $(CURDIR)/models:/app/models:ro credit-risk-decision-engine

compose-up:
	docker compose up --build
