# src/forecasting/ets_arima_model.py
"""
ETS / ARIMA statistical baseline forecaster.
Uses auto-selection between ETS and ARIMA via AIC comparison.
Intentionally simple — its job is to be the honest baseline
that neural and tree models must beat to justify their complexity.
"""

import numpy as np
import pandas as pd
import mlflow
from pathlib import Path
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from sklearn.metrics import mean_absolute_percentage_error
import warnings
warnings.filterwarnings("ignore")

# ── CONFIG ──────────────────────────────────────────────────────────────────

TARGET_COL = "total_revenue"
DATE_COL   = "date"
MODEL_NAME = "ets"
DATA_PATH  = Path("data/raw/revenue_timeseries.parquet")

ETS_PARAMS = {
    "trend":       "add",
    "seasonal":    "add",
    "seasonal_periods": 7,       # weekly seasonality
    "damped_trend": True,
    "initialization_method": "estimated",
}

ARIMA_ORDER        = (2, 1, 2)   # (p, d, q)
ARIMA_SEASONAL_ORDER = (1, 1, 1, 7)


# ── STATIONARITY CHECK ───────────────────────────────────────────────────────

def is_stationary(series: pd.Series, significance: float = 0.05) -> bool:
    result = adfuller(series.dropna())
    return result[1] < significance   # p-value < 0.05 → stationary


# ── MODEL ────────────────────────────────────────────────────────────────────

class ETSForecaster:
    """
    Fits both ETS and ARIMA, selects winner by val MAPE,
    exposes unified .fit() / .predict() interface for the backtest engine.
    """

    def __init__(self):
        self.model       = None
        self.model_type  = None    # "ets" or "arima"
        self._train_series = None

    def fit(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame = None,
        log_mlflow: bool = True
    ) -> "ETSForecaster":

        train_df = train_df.sort_values(DATE_COL)
        y_train  = train_df[TARGET_COL].values

        if log_mlflow:
            mlflow.set_experiment("anthropic_forecast")
            mlflow.start_run(run_name=f"{MODEL_NAME}_train")

        ets_mape   = self._try_ets(y_train, val_df)
        arima_mape = self._try_arima(y_train, val_df)

        # Select best
        if ets_mape <= arima_mape:
            self.model_type = "ets"
            self.model = ExponentialSmoothing(y_train, **ETS_PARAMS).fit(
                optimized=True, use_brute=False
            )
            val_mape = ets_mape
        else:
            self.model_type = "arima"
            self.model = ARIMA(y_train, order=ARIMA_ORDER).fit()
            val_mape = arima_mape

        self._train_series = y_train
        self._train_df     = train_df

        print(f"  [ETS/ARIMA] Selected: {self.model_type.upper()}  "
              f"Val MAPE: {val_mape*100:.2f}%")

        if log_mlflow:
            mlflow.log_param("selected_model", self.model_type)
            mlflow.log_metric("val_mape", val_mape)
            mlflow.end_run()

        return self

    def _try_ets(self, y_train: np.ndarray, val_df: pd.DataFrame) -> float:
        try:
            m = ExponentialSmoothing(y_train, **ETS_PARAMS).fit(
                optimized=True, use_brute=False
            )
            if val_df is not None and len(val_df) > 0:
                preds = m.forecast(len(val_df))
                return mean_absolute_percentage_error(
                    val_df[TARGET_COL].values, preds
                )
            return m.aic
        except Exception:
            return np.inf

    def _try_arima(self, y_train: np.ndarray, val_df: pd.DataFrame) -> float:
        try:
            m = ARIMA(y_train, order=ARIMA_ORDER).fit()
            if val_df is not None and len(val_df) > 0:
                preds = m.forecast(steps=len(val_df))
                return mean_absolute_percentage_error(
                    val_df[TARGET_COL].values, preds
                )
            return m.aic
        except Exception:
            return np.inf

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        horizon = len(df)
        df      = df.sort_values(DATE_COL).reset_index(drop=True)

        if self.model_type == "ets":
            preds = self.model.forecast(horizon)
        else:
            preds = self.model.forecast(steps=horizon)

        return pd.DataFrame({
            "date":     pd.to_datetime(df[DATE_COL].values),
            "y_pred":   preds,
            "y_actual": df[TARGET_COL].values,
            "model":    MODEL_NAME,
        })


# ── STANDALONE RUN ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    df = pd.read_parquet(DATA_PATH)
    df[DATE_COL] = pd.to_datetime(df[DATE_COL])

    n     = len(df)
    train = df.iloc[:int(n * 0.80)]
    val   = df.iloc[int(n * 0.80):int(n * 0.90)]
    test  = df.iloc[int(n * 0.90):]

    print("\n[ETS/ARIMA] Fitting model...")
    model = ETSForecaster()
    model.fit(train, val, log_mlflow=False)

    print("\n[ETS/ARIMA] Predicting on test set...")
    preds = model.predict(test)
    mape  = mean_absolute_percentage_error(preds["y_actual"], preds["y_pred"])
    print(f"  Test MAPE : {mape*100:.2f}%")
    print(f"  Sample:\n{preds.head()}")