# AnthropicForecast: Consumption-Based Revenue Intelligence &amp; Launch Incrementality Engine

A production-grade revenue forecasting and causal measurement system built to mirror Finance Forecasting worflow at Antrhopic —— multi-method time-series forecasting, rolling backtesting, launch incrementality measurement, and a queryable DuckDB forecast store.

![anthropic-forest-engine demo](docs/demo.gif)

## The console

The serving layer is an interactive revenue intelligence console (`dashboard/app.py`):

- **Live sidebar filters** — date range, cohorts, forecast models, launch events and a minimum daily-revenue threshold; every chart, table and KPI re-renders instantly.
- **KPI cards with deltas** — filtered revenue vs. the prior equal-length period, average daily revenue, tokens consumed, best model by MAPE, launches in window.
- **Animated charts** — Plotly `animation_frame` views: a cumulative cohort revenue race by month and backtest MAPE by rolling window, both playable.
- **3D revenue surface** — a rotatable `Scatter3d` of every day in date × token-usage × revenue space, plus a month × cohort **surface terrain** of revenue (drag to orbit, scroll to zoom).
- **Forecast view** — forecast vs. actuals with a 90% band and launch-event overlays per model.
- **Incrementality view** — per-launch consensus lift cards with confidence intervals and a method-by-method (DiD / BSTS / Synthetic Control) breakdown.
- **SQL explorer & exec memo** — ad-hoc SQL against the DuckDB forecast store and a memo generated from the latest leaderboard + causal snapshot.
- **Dark UI** — gradient hero header, glass KPI cards and a custom dark theme (`.streamlit/config.toml` + inline CSS). The console runs standalone from the repo contents on a deterministic dataset derived from the project's own revenue simulation; a populated DuckDB store, when present, feeds the leaderboard, causal, SQL and memo views directly.

## Project Structure
<img width="362" height="674" alt="image" src="https://github.com/user-attachments/assets/30126fb6-1545-4226-9aa7-65d6f310d964" />

## What This System Does
**Module 1 —— Multi-Method revenue Forecaster + Backtesting**
Simulates Anthropic-style API revenue: daily token usage x price tiers, with trend, seasonality, noise, and 3 injected launch events. Trains fourcast families and runs a 90-day rolling backfest.

<img width="495" height="192" alt="image" src="https://github.com/user-attachments/assets/7b3caefe-aac6-4230-ad8f-b22aa5bcdf08" />

Accuract metrics per model: **MAPE, WAPE, Bias** published as a standing leaderboard.

## Module 2  Launch Incremntality Causal Engine
For each of 3 simulated product launches (new model release, price chage, new API tier):
<img width="564" height="162" alt="image" src="https://github.com/user-attachments/assets/795aaffa-8918-4ce6-ba4b-e6de926e35a1" />

Output per launch: lift estimate, confidence interval, method comparison card.

## Module 3 —— DuckDB Forecast Store + Streamlit Dashboard
All module runs, backfests, and causal outputs are written to a queryable DuckDB forecast store. Streamlit surfaces:
- Forecast vs. actuals chart with launch event overlays
- Cross-methodology accuracy leaderboard (cycle-over-cycle)
- Per-launch incrementality cards (lift %, CI, method)
- Claude API tab: auto-generates exec-ready forecast memo

## Stack
Python 3.11
DuckDB
Prophet
NeuralForecast (N-HiTS)
LightGBM
statsmodels
tfcausalimpact
MLflow
Apache Airflow
Streamlit
Anthropic Claude API
pytest

## Quickstart
### 1. Clone and set up environment
git clone https://github.com/sajansshergill/anthropic-forecast
cd anthropic-forecast
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

### 2. Add your Anthropic API key
cp .env.example .env
# Edit .env → ANTHROPIC_API_KEY=your_key_here

### 3. Generate synthetic revenue data
python src/simulation/generate_revenue.py

### 4. Run feature engineering
python src/features/feature_engineering.py

### 5. Train all models + run rolling backtest
make backtest

### 6. Run causal incrementality engine
make causal

### 7. Launch Streamlit dashboard
streamlit run dashboard/app.py

### 8. (Optional) Trigger full Airflow DAG
airflow dags trigger forecast_pipeline

## Makefile Commands
make simulate       # Generate synthetic revenue time series
make features       # Build DuckDB feature layer
make backtest       # Train all 4 models + rolling backtest + accuracy leaderboard
make causal         # Run DiD + BSTS + Synthetic Control for all 3 launches
make store          # Write all outputs to DuckDB forecast store
make dashboard      # Launch Streamlit app
make test           # Run pytest suite
make all            # Full pipeline end-to-end

## Key Design Decisions
**Why DuckDB as the forecast store?** Zero-infrastructure, columnar, SQL-queryable —— all model runs and incrementality outputs land in a single .duckdb file that downstream consumers (capacity planning, board reporting) can query directly with SQL.

**Why rolling backtest over a single train/test split?** A single split is gameable. Rolling windows simulate how the forecast would have performed on consecutive out-of sample periods —— the same bar a production forecasting team applies when scoring accuracy on the same out-of sample window.

**Why three causal methods per launch?** No single method dominates under all conditions. DiD is fast and interpretable; BSTS handles structural breaks; Synthetic Control works when control cohorts are few. Comparing all three on the same event builds trust in the estimate.

**Why N-HiTS over a simpler neutral approach?** N-HiTS (Hierarchical Interpolation for Time Series) handles multi-scale seasonality efficiently and outperfroms vanilla LSTMs on consumption-style revenue data with irregular demand spikes.

## Metrics Tracked (MLflow)
<img width="547" height="268" alt="image" src="https://github.com/user-attachments/assets/de24ffd1-75eb-4898-a112-bb8ee9364b23" />

## Build Order(Recommended)
1. generate_revenue.py —— data foundation first, inject the 3 launch events cleanly
2. lgbm_model.py + rolling_backtest.py —— fastest model to validate the backtest engine
3. prophet_model.py —— add launch regressors once backtest loop is working
4. did_model.py —— simplest causal method, validate lift estimate logic
5. bsts_model.py + synthetic_control.py —— add remaining causal methods
6. store.py —— wire DuckDB after all outputs exist
7. app.py —— Streamlit dashboard last, everything feeds into it
8. claude_memo.py —— Claude API exec memo tab as the final layer
