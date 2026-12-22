UV ?= $(shell command -v uv 2>/dev/null || echo $(HOME)/.local/bin/uv)

.PHONY: demo install web test test-fast lint bench docker clean

## One command: install everything that is missing and start the full demo
demo: install web
	$(UV) run openfleet demo

install:
	@command -v $(UV) >/dev/null 2>&1 || (curl -LsSf https://astral.sh/uv/install.sh | sh)
	$(UV) sync

web:
	@test -f web/dist/index.html || (cd web && npm ci --no-audit --no-fund && npm run build)

test:
	$(UV) run pytest -n auto -q -m "not slow"
	cd web && npm test

## Fast feedback loop: unit tests only (skips multi-minute whole-shift simulations)
test-fast:
	$(UV) run pytest -n auto -q --ignore=tests/test_system.py --ignore=tests/test_network.py --ignore=tests/test_vda5050.py
	cd web && npm test

lint:
	$(UV) run ruff check src tests scripts
	$(UV) run ruff format --check src tests scripts
	$(UV) run python scripts/render_readme.py --check

## Reproduce every number of the README (slow; see docs/benchmarks.md)
bench:
	$(UV) run --group train python scripts/reproduce_all.py

docker:
	docker compose up --build

clean:
	rm -rf web/dist .pytest_cache .ruff_cache
