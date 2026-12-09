.PHONY: api dev test embed

api:
	uvicorn feedback_insights.api:app --reload --port 8001

# API and web page together in one terminal; Ctrl+C stops both.
dev:
	@trap 'kill 0' INT TERM EXIT; \
	.venv/bin/uvicorn feedback_insights.api:app --reload --port 8001 & \
	cd web && npm run dev

test:
	TEST_DATABASE_URL=postgresql://feedback:feedback@localhost:5432/feedback pytest -v

embed:
	python -m setup.embed
