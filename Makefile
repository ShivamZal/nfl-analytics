PY ?= python3
VENV ?= .venv
BIN := $(VENV)/bin
export PYTHONPATH := src:.

.PHONY: setup build build-full refresh tune build-extended odds scores demo-odds dashboard scheduler test smoke lint clean-warehouse

setup:            ## create venv + install deps (needs Python >= 3.10)
	@$(PY) -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else "Python >= 3.10 required (macOS: brew install python@3.12, then make setup PY=python3.12)")'
	$(PY) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -r requirements-dev.txt
	@test -f .env || cp .env.example .env

build:            ## ingest (TTL-aware) + transform + backtest + predictions (~5 min first run)
	$(BIN)/python -m nfl_analytics.pipelines.build

tune:             ## re-select game-model hyperparameters on the validation season, then build
	$(BIN)/python -m nfl_analytics.pipelines.build --tune

refresh:          ## fast in-season refresh: new data + predictions, no backtest
	$(BIN)/python -m nfl_analytics.pipelines.build --skip-backtest

build-extended:   ## experiment: train with 2018+ history into data_extended/ (dashboard coverage unchanged)
	mkdir -p data_extended && ln -sfn ../data/raw data_extended/raw
	NFL_DATA_DIR=./data_extended $(BIN)/python -m nfl_analytics.pipelines.build --history-start 2018 --tune

odds:             ## sportsbook game lines + props (requires ODDS_API_KEY; respects min interval + budget)
	$(BIN)/python -m nfl_analytics.pipelines.odds --games --props

scores:           ## live scores during game windows (requires ODDS_API_KEY)
	$(BIN)/python -m nfl_analytics.pipelines.odds --scores

demo-odds:        ## SYNTHETIC, clearly-labeled prop lines for exploring the props page without a key
	$(BIN)/python -m nfl_analytics.pipelines.odds --demo

dashboard:
	$(BIN)/streamlit run dashboard/app.py

scheduler:        ## long-running refresher (stats hourly on game days, odds per ODDS_MIN_REFRESH_MINUTES)
	$(BIN)/python -m nfl_analytics.pipelines.scheduler

test:
	$(BIN)/pytest

smoke:            ## execute every dashboard page headlessly with a Streamlit stub
	$(BIN)/python scripts/smoke_dashboard.py

lint:
	$(BIN)/ruff check src dashboard tests

clean-warehouse:  ## drop derived warehouse (raw snapshots and prediction history in it are lost!)
	rm -f data/warehouse/nfl.sqlite*
