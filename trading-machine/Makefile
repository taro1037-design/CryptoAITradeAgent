.DEFAULT_GOAL := help
PY := .venv/bin/python
VENV := .venv

.PHONY: help setup test lint typecheck backtest paper dashboard health audit benchmark scenarios adversarial clean docker-build docker-paper check

help: ## Show available commands
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "};{printf "  \033[36m%-16s\033[0m %s\n",$$1,$$2}'

$(VENV):
	uv venv --python 3.12 $(VENV) || python3.12 -m venv $(VENV)

setup: $(VENV) ## Create the venv and install dependencies
	uv pip install --python $(PY) -e ".[dev,exchange]" || $(PY) -m pip install -e ".[dev,exchange]"
	@echo "Setup complete. Default mode is PAPER; live trading is disabled."

test: ## Run the full test suite
	$(PY) -m pytest tests/ -q

test-cov: ## Run tests with coverage
	$(PY) -m pytest tests/ -q --cov --cov-report=term-missing

adversarial: ## Run only the adversarial containment suite
	$(PY) -m pytest tests/adversarial/ -v

scenarios: ## Run the deterministic paper-trading scenario suite
	$(PY) -m pytest tests/adversarial/test_scenarios.py -v

benchmark: ## Measure per-stage latency of the trading cycle
	PYTHONPATH=. $(PY) scripts/benchmark.py

lint: ## Lint and format-check
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

lint-fix: ## Auto-fix lint issues
	$(PY) -m ruff check --fix .
	$(PY) -m ruff format .

typecheck: ## Static type check
	$(PY) -m mypy core risk execution data research ai monitoring storage apps

check: lint test ## Lint and test (what CI runs)

audit: ## Run the lookahead and recursive bias audits
	$(PY) -m apps.cli audit

backtest: ## Run a backtest on synthetic data
	$(PY) -m apps.cli backtest --bars 3000

paper: ## Run paper trading (the default mode)
	$(PY) -m apps.cli paper --cycles 10

dashboard: ## Show the dashboard
	$(PY) -m apps.cli dashboard

health: ## Health check
	$(PY) -m apps.cli health

config: ## Show the effective configuration
	$(PY) -m apps.cli config

docker-build: ## Build the container image
	docker build -f docker/Dockerfile -t trading-machine:latest .

docker-paper: ## Run paper trading in Docker
	docker compose -f docker/docker-compose.yml up paper

clean: ## Remove caches and build artifacts
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage build dist
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
