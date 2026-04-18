# src/forecasting/neural_model.py
"""
N-HiTS neural revenue forecaster via NeuralForecast.
N-HiTS (Hierarchical Interpolation for Time Series) handles
multi-scale seasonality efficiently — outperforms vanilla LSTMs
on consumption-style revenue with irregular demand spikes.
"""

import pandas as pd
import mlflow
from pathlib import Path
from neuralforecast import NeuralForecast
from neuralforecast.models import NHITS
from neuralforecast.losses.pytorch import MAE
from sklearn.metrics import mean_absolute_percentage_error
import logging
import warnings
warnings.filterwarnings("ignore")
logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)

# ── CONFIG ──────────────────────────────────────────────────────────────────

TARGET_COL  = "total_revenue"
DATE_COL    = "date"
MODEL_NAME  = "neural"
DATA_PATH   = Path("data/raw/revenue_timeseries.parquet")
FREQ        = "D"            # daily frequency

LAUNCH_COLS = [
    "launch_claude_2_release",
    "launch_api_price_reduction",
    "launch_enterprise_tier_launch",
]

NHITS_PARAMS = {
    "h":             30,          # forecast horizon — matches backtest HORIZON
    "input_size":    90,          # lookback window (3× horizon is a good prior)
    "n_freq_downsample": [4, 2, 1],  # hierarchical downsampling rates
    "mlp_units":     [[512, 512], [512, 512], [512, 512]],
    "n_blocks":      [1, 1, 1],
    "dropout_prob_theta": 0.1,
    "loss":          MAE(),
    "learning_rate": 1e-3,
    "max_steps":     500,
    "val_check_steps": 50,
    "early_stop_patience_steps": 5,
    "scaler_type":   "standard",
    "batch_size":    32,
    "random_seed":   42,
    "accelerator":   "cpu",       # swap to "gpu" if available
}


# ── HELPERS ─────────────────────────────────────────────────────────────────

def to_nf_df(
    df: pd.DataFrame,
    unique_id: str = "anthropic_api",
    include_exog: bool = True
) -> pd.DataFrame:
    """
    NeuralForecast expects columns: unique_id, ds, y
    + optional exogenous regressors as extra columns.
    """
    out = pd.DataFrame({
        "unique_id": unique_id,
        "ds":        pd.to_datetime(df[DATE_COL]),
        "y":         df[TARGET_COL].values,
    })

    if include_exog:
        for col in LAUNCH_COLS:
            out[col] = df[col].values if col in df.columns else 0

    return out.reset_index(drop=True)


def from_nf_forecast(
    forecast_df: pd.DataFrame,
    actual_df: pd.DataFrame
) -> pd.DataFrame:
    """Convert NeuralForecast output back to backtest engine schema."""
    pred_col = "NHITS"   # NeuralForecast names the col after the model class

    result = pd.DataFrame({
        "date":     pd.to_datetime(forecast_df["ds"].values),
        "y_pred":   forecast_df[pred_col].values,
        "y_actual": actual_df[TARGET_COL].values[:len(forecast_df)],
        "model":    MODEL_NAME,
    })
    return result


# ── MODEL ────────────────────────────────────────────────────────────────────

class NeuralForecaster:

    def __init__(self, params: dict = None):
        self.params = params or NHITS_PARAMS
        self.nf     = None
        self._last_train_df = None

    def fit(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame = None,
        log_mlflow: bool = True
    ) -> "NeuralForecaster":

        train_df = train_df.sort_values(DATE_COL).reset_index(drop=True)
        nf_train = to_nf_df(train_df)

        # NeuralForecast handles val split internally via val_size
        val_size = len(val_df) if val_df is not None else self.params["h"]

        def _train_and_eval() -> None:
            model = NHITS(
                **{k: v for k, v in self.params.items() if k != "accelerator"},
                accelerator=self.params.get("accelerator", "cpu"),
            )

            self.nf = NeuralForecast(
                models=[model],
                freq=FREQ,
            )
            self.nf.fit(df=nf_train, val_size=val_size)
            self._last_train_df = train_df

            # Val MAPE
            if val_df is not None and len(val_df) > 0:
                try:
                    preds = self.predict(val_df)
                    val_mape = mean_absolute_percentage_error(
                        preds["y_actual"], preds["y_pred"]
                    )
                    print(f"  [Neural/N-HiTS] Val MAPE: {val_mape*100:.2f}%")
                    mlflow.log_metric("val_mape", val_mape)
                except Exception as e:
                    print(f"  [Neural/N-HiTS] Val eval skipped: {e}")

        if log_mlflow:
            mlflow.set_experiment("anthropic_forecast")
            with mlflow.start_run(run_name=f"{MODEL_NAME}_train"):
                mlflow.log_params({
                    k: str(v) for k, v in self.params.items()
                    if not callable(v)
                })
                _train_and_eval()
        else:
            _train_and_eval()

        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        NeuralForecast predicts h steps ahead from the end of training data.
        This returns the next horizon predictions and pairs them with the
        provided actuals (for backtesting/metrics).
        The test df is used only to extract actuals for metric computation.
        """
        if self.nf is None or self._last_train_df is None:
            raise RuntimeError("Model is not fit yet. Call fit() before predict().")

        df = df.sort_values(DATE_COL).reset_index(drop=True)
        forecast_df = self.nf.predict(futr_df=None)

        # Trim forecast to match test window length
        horizon = min(len(df), self.params["h"])
        forecast_df = forecast_df.head(horizon).reset_index(drop=True)

        return from_nf_forecast(forecast_df, df)

    def predict_future(self, horizon_days: int = None) -> pd.DataFrame:
        """Forward forecast beyond training window."""
        if self.nf is None:
            raise RuntimeError("Model is not fit yet. Call fit() before predict_future().")
        forecast_df = self.nf.predict()
        if horizon_days is not None:
            forecast_df = forecast_df.head(int(horizon_days)).reset_index(drop=True)
        pred_col    = "NHITS"
        return pd.DataFrame({
            "date":    pd.to_datetime(forecast_df["ds"].values),
            "y_pred":  forecast_df[pred_col].values,
            "model":   MODEL_NAME,
        })


# ── STANDALONE RUN ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    df = pd.read_parquet(DATA_PATH)
    df[DATE_COL] = pd.to_datetime(df[DATE_COL])

    n     = len(df)
    train = df.iloc[:int(n * 0.80)]
    val   = df.iloc[int(n * 0.80):int(n * 0.90)]
    test  = df.iloc[int(n * 0.90):]

    print("\n[Neural/N-HiTS] Fitting model (this takes ~2 min on CPU)...")
    model = NeuralForecaster()
    model.fit(train, val, log_mlflow=False)

    print("\n[Neural/N-HiTS] Predicting on test set...")
    preds = model.predict(test)
    mape  = mean_absolute_percentage_error(preds["y_actual"], preds["y_pred"])
    print(f"  Test MAPE : {mape*100:.2f}%")
    print(f"  Sample:\n{preds.head()}")

    print("\n[Neural/N-HiTS] Forward forecast — next 30 days:")
    future = model.predict_future()
    print(future)