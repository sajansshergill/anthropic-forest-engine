# AnthropicForecast — Makefile (run from repo root)
.PHONY: simulate features backtest causal store pipeline dashboard test all clean

PYTHON ?= python

simulate:
	$(PYTHON) src/simulation/generate_revenue.py

features:
	$(PYTHON) src/features/feature_engineering.py

backtest:
	$(PYTHON) src/backtesting/rolling_backtest.py --models lgbm,prophet,ets

causal:
	$(PYTHON) src/causal/did_model.py
	$(PYTHON) src/causal/bsts_model.py
	$(PYTHON) src/causal/synthetic_control.py

store:
	$(PYTHON) src/forecast_store/store.py

pipeline:
	$(PYTHON) -m src.pipeline.run_pipeline --models lgbm,prophet,ets

dashboard:
	streamlit run dashboard/app.py

test:
	$(PYTHON) -m pytest tests/ -q

all: pipeline

clean:
	rm -rf data/forecast_store.duckdb data/features/revenue_features.duckdb mlruns .pytest_cache
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
