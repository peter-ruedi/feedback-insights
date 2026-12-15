# Use the project's virtualenv if it exists, so targets work without
# activating it; fall back to whatever `python` is on PATH otherwise.
VENV ?= .venv
PYTHON ?= $(if $(wildcard $(VENV)/bin/python),$(VENV)/bin/python,python)

# huggingface_hub (used by fastembed) otherwise fetches huggingface.co/api/agent-harnesses
# to tag requests with the AI agent running the process. Model downloads still work.
export HF_HUB_DISABLE_TELEMETRY := 1

.PHONY: api dev test lint format embed eval

api:
	$(PYTHON) -m uvicorn feedback_insights.api:app --reload --port 8001

# API and web page together in one terminal; Ctrl+C stops both.
dev:
	@trap 'kill 0' INT TERM EXIT; \
	$(PYTHON) -m uvicorn feedback_insights.api:app --reload --port 8001 & \
	cd web && npm run dev

test:
	TEST_DATABASE_URL=postgresql://feedback:feedback@localhost:5432/feedback $(PYTHON) -m pytest -v

# Check only, changes nothing; CI runs the same checks. Run before pushing.
lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .
	cd web && ./node_modules/.bin/prettier --check . && npm run lint

# Fix what can be fixed automatically: lint autofixes, then formatting.
format:
	$(PYTHON) -m ruff check --fix --exit-zero .
	$(PYTHON) -m ruff format .
	cd web && ./node_modules/.bin/prettier --write --log-level warn .

embed:
	$(PYTHON) -m setup.embed

eval:
	$(PYTHON) eval/run_retrieval.py