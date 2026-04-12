# src/forecasting/prophet_model.py
"""
Prophet revenue forecaster.
Uses additive decomposition with launch-date event regressors
so structural step-changes from product launches are modeled
explicitly rather than treated as anomalies.
"""

import numpy as np
import pandas as pd
import mlflow
from pathlib import Path
from prophet import Prophet
from sklearn.metrics import mean_absolute_percentage_error
import logging
import warnings
warnings.filterwarnings("ignore")
logging.getLogger("prophet").setLevel(logging.ERROR)
logging.getLogger("cmdstanpy").setLevel(logging.ERROR)

# ── CONFIG ──────────────────────────────────────────────────────────────────

TARGET_COL  = "total_revenue"
DATE_COL    = "date"
MODEL_NAME  = "prophet"
DATA_PATH   = Path("data/raw/revenue_timeseries.parquet")

LAUNCH_COLS = [
    "launch_claude_2_release",
    "launch_api_price_reduction",
    "launch_enterprise_tier_launch",
]

PROPHET_PARAMS = {
    "growth":              "linear",
    "seasonality_mode":    "multiplicative",   # revenue scales with trend
    "yearly_seasonality":  True,
    "weekly_seasonality":  True,
    "daily_seasonality":   False,
    "changepoint_prior_scale":   0.15,         # flexible trend — launches cause real breaks
    "seasonality_prior_scale":   10.0,
    "interval_width":            0.95,
}

# Additional Fourier seasonality for Q4 budget-flush pattern
QUARTERLY_FOURIER = {"name": "quarterly", "period": 91.25, "fourier_order": 5}


# ── HELPERS ─────────────────────────────────────────────────────────────────

def to_prophet_df(df: pd.DataFrame, include_regressors: bool = True) -> pd.DataFrame:
    """
    Prophet requires columns named exactly 'ds' and 'y'.
    Attach launch event regressors as additional columns.
    """
    out = pd.DataFrame({
        "ds": pd.to_datetime(df[DATE_COL]),
        "y":  df[TARGET_COL].values,
    })
    if include_regressors:
        for col in LAUNCH_COLS:
            if col in df.columns:
                out[col] = df[col].values
            else:
                out[col] = 0
    return out


def build_changepoints(event_dates: list[str], n_around: int = 3) -> list[str]:
    """
    Seed Prophet's changepoint candidates with dates around each launch.
    This gives Prophet a strong prior that breaks happen near launches.
    """
    dates = []
    for d in event_dates:
        base = pd.Timestamp(d)
        for offset in range(-n_around, n_around + 1):
            dates.append(str((base + pd.Timedelta(days=offset)).date()))
    return sorted(list(set(dates)))


LAUNCH_DATES      = ["2023-03-15", "2023-09-01", "2024-04-10"]
SEEDED_CHANGEPOINTS = build_changepoints(LAUNCH_DATES)


# ── MODEL ───────────────────────────────────────────────────────────────────

class ProphetForecaster:

    def __init__(self, params: dict = PROPHET_PARAMS):
        self.params  = params
        self.model   = None

    def _build_model(self) -> Prophet:
        # Regressor priors are set per-column in add_regressor (Prophet>=1.1
        # dropped extra_regressors_prior_scale from the constructor).
        m = Prophet(**self.params)

        # Quarterly seasonality
        m.add_seasonality(**QUARTERLY_FOURIER)

        # Launch event regressors — each is a permanent step indicator
        for col in LAUNCH_COLS:
            m.add_regressor(col, prior_scale=0.5, standardize=False)

        return m

    def fit(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame = None,     # kept for backtest interface parity
        log_mlflow: bool = True
    ) -> "ProphetForecaster":

        prophet_train = to_prophet_df(train_df)

        if log_mlflow:
            mlflow.set_experiment("anthropic_forecast")
            mlflow.start_run(run_name=f"{MODEL_NAME}_train")
            mlflow.log_params(self.params)

        self.model = self._build_model()
        self.model.fit(prophet_train)

        if val_df is not None and len(val_df) > 0:
            val_preds = self._predict_on(val_df)
            val_mape  = mean_absolute_percentage_error(
                val_preds["y_actual"], val_preds["y_pred"]
            )
            print(f"  [Prophet] Val MAPE: {val_mape*100:.2f}%")
            if log_mlflow:
                mlflow.log_metric("val_mape", val_mape)

        if log_mlflow:
            mlflow.end_run()

        return self

    def _predict_on(self, df: pd.DataFrame) -> pd.DataFrame:
        future = to_prophet_df(df, include_regressors=True)
        forecast = self.model.predict(future)
        return pd.DataFrame({
            "date":     pd.to_datetime(df[DATE_COL].values),
            "y_pred":   forecast["yhat"].values,
            "y_actual": df[TARGET_COL].values,
            "y_lower":  forecast["yhat_lower"].values,
            "y_upper":  forecast["yhat_upper"].values,
            "model":    MODEL_NAME,
        })

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Public interface — matches backtest engine contract."""
        return self._predict_on(df)

    def predict_future(self, horizon_days: int, last_known_df: pd.DataFrame) -> pd.DataFrame:
        """
        Produce a forward-looking forecast beyond the training window.
        Regressors for future dates are set based on the last known state
        (i.e. all launches that happened before today stay active).
        """
        future = self.model.make_future_dataframe(periods=horizon_days)

        # Carry forward regressor states
        last_row = last_known_df.sort_values(DATE_COL).iloc[-1]
        for col in LAUNCH_COLS:
            val = int(last_row[col]) if col in last_row.index else 0
            future[col] = val

        forecast = self.model.predict(future)
        forecast = forecast.tail(horizon_days).reset_index(drop=True)

        return pd.DataFrame({
            "date":    forecast["ds"],
            "y_pred":  forecast["yhat"],
            "y_lower": forecast["yhat_lower"],
            "y_upper": forecast["yhat_upper"],
            "model":   MODEL_NAME,
        })

    def components(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return trend + seasonality decomposition for a given window."""
        future   = to_prophet_df(df, include_regressors=True)
        forecast = self.model.predict(future)
        cols     = ["ds", "trend", "weekly", "yearly", "quarterly"] + LAUNCH_COLS
        cols     = [c for c in cols if c in forecast.columns]
        return forecast[cols].rename(columns={"ds": "date"})


# ── STANDALONE RUN ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    df = pd.read_parquet(DATA_PATH)
    df[DATE_COL] = pd.to_datetime(df[DATE_COL])

    n     = len(df)
    train = df.iloc[:int(n * 0.80)]
    val   = df.iloc[int(n * 0.80):int(n * 0.90)]
    test  = df.iloc[int(n * 0.90):]

    print("\n[Prophet] Fitting model...")
    model = ProphetForecaster()
    model.fit(train, val, log_mlflow=False)

    print("\n[Prophet] Predicting on test set...")
    preds = model.predict(test)
    mape  = mean_absolute_percentage_error(preds["y_actual"], preds["y_pred"])
    print(f"  Test MAPE : {mape*100:.2f}%")
    print(f"  Sample:\n{preds.head()}")

    print("\n[Prophet] Forward forecast — next 90 days...")
    future_preds = model.predict_future(90, df)
    print(future_preds.tail())

    print("\n[Prophet] Decomposition components sample:")
    comps = model.components(test)
    print(comps.head())