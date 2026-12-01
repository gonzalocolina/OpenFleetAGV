UV ?= $(shell command -v uv 2>/dev/null || echo $(HOME)/.local/bin/uv)

.PHONY: demo install web test lint bench llm docker clean

## One command: install everything that is missing and start the full demo
demo: install web
	$(UV) run openfleet demo

install:
	@command -v $(UV) >/dev/null 2>&1 || (curl -LsSf https://astral.sh/uv/install.sh | sh)
	$(UV) sync

web:
	@test -f web/dist/index.html || (cd web && npm ci --no-audit --no-fund && npm run build)

test:
	$(UV) run pytest -q -m "not slow"
	cd web && npm test

lint:
	$(UV) run ruff check src tests scripts
	$(UV) run ruff format --check src tests scripts

## Reproduce every number of the README (slow; see docs/benchmarks.md)
bench:
	$(UV) run --group train python scripts/reproduce_all.py

## Optional: download llama.cpp + a small local LLM for the chat assistant (CPU)
llm:
	$(UV) run python scripts/setup_llm.py

docker:
	docker compose up --build

clean:
	rm -rf web/dist .pytest_cache .ruff_cache
