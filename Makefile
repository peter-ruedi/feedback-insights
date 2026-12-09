.PHONY: api dev test lint format embed eval

api:
	uvicorn feedback_insights.api:app --reload --port 8001

# API and web page together in one terminal; Ctrl+C stops both.
dev:
	@trap 'kill 0' INT TERM EXIT; \
	.venv/bin/uvicorn feedback_insights.api:app --reload --port 8001 & \
	cd web && npm run dev

test:
	TEST_DATABASE_URL=postgresql://feedback:feedback@localhost:5432/feedback .venv/bin/pytest -v

# Check only, changes nothing; CI runs the same checks. Run before pushing.
lint:
	.venv/bin/ruff check .
	.venv/bin/ruff format --check .
	cd web && ./node_modules/.bin/prettier --check . && npm run lint

# Fix what can be fixed automatically: lint autofixes, then formatting.
format:
	.venv/bin/ruff check --fix --exit-zero .
	.venv/bin/ruff format .
	cd web && ./node_modules/.bin/prettier --write --log-level warn .

embed:
	python -m setup.embed

eval:
	python eval/run_retrieval.py