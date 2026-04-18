# src/backtesting/rolling_backtest.py
"""
Rolling-window backtest engine.
Trains each model on an expanding window, evaluates on the next
HORIZON days, accumulates MAPE / WAPE / Bias per window,
and publishes a cross-methodology accuracy leaderboard.
"""

import sys
from pathlib import Path

# Running as `python src/backtesting/rolling_backtest.py` puts `src/backtesting`
# on sys.path; ensure repo root is there so `import src.forecasting...` works.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import pandas as pd
import mlflow
from datetime import timedelta
from sklearn.metrics import mean_absolute_percentage_error
import warnings
warnings.filterwarnings("ignore")

# ── CONFIG ──────────────────────────────────────────────────────────────────

DATA_PATH      = Path("data/raw/revenue_timeseries.parquet")
RESULTS_DIR    = Path("data/backtesting")
DATE_COL       = "date"
TARGET_COL     = "total_revenue"

HORIZON        = 30          # forecast horizon in days per window
INITIAL_TRAIN  = 365         # minimum training days before first window
STEP           = 30          # roll forward this many days between windows
N_WINDOWS      = 9           # total backtest windows (covers ~9 months)


# ── METRICS ─────────────────────────────────────────────────────────────────

def mape(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(mean_absolute_percentage_error(actual, predicted))

def wape(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Weighted Absolute Percentage Error — less sensitive to small actuals."""
    return float(np.sum(np.abs(actual - predicted)) / np.sum(np.abs(actual)))

def bias(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Directional bias: positive = over-forecast, negative = under-forecast."""
    return float(np.mean((predicted - actual) / (actual + 1e-9)))

def compute_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    return {
        "mape": mape(actual, predicted),
        "wape": wape(actual, predicted),
        "bias": bias(actual, predicted),
    }


# ── MODEL REGISTRY ──────────────────────────────────────────────────────────
# Each adapter must expose .fit(train_df, val_df) and .predict(test_df)
# returning a DataFrame with columns [date, y_pred, y_actual, model].

def _get_lgbm():
    from src.forecasting.lgbm_model import LGBMForecaster
    return LGBMForecaster()

def _get_prophet():
    try:
        from src.forecasting.prophet_model import ProphetForecaster
        return ProphetForecaster()
    except ImportError:
        return None

def _get_ets():
    try:
        from src.forecasting.ets_arima_model import ETSForecaster
        return ETSForecaster()
    except ImportError:
        return None

def _get_neural():
    try:
        from src.forecasting.neural_model import NeuralForecaster
        return NeuralForecaster()
    except ImportError:
        return None

MODEL_REGISTRY = {
    "lgbm":    _get_lgbm,
    "prophet": _get_prophet,
    "ets":     _get_ets,
    "neural":  _get_neural,
}


# ── WINDOW BUILDER ───────────────────────────────────────────────────────────

def build_windows(df: pd.DataFrame) -> list[dict]:
    """
    Returns a list of dicts, each describing one backtest window:
      train_end  → last date of training data
      val_start  → start of validation slice (last 60 days of train)
      test_start → first date of evaluation window
      test_end   → last date of evaluation window
    """
    df = df.sort_values(DATE_COL).reset_index(drop=True)
    min_date   = df[DATE_COL].min()
    windows    = []

    for i in range(N_WINDOWS):
        train_end_idx  = INITIAL_TRAIN + i * STEP - 1
        if train_end_idx + HORIZON >= len(df):
            break

        train_end  = df.loc[train_end_idx, DATE_COL]
        val_start  = df.loc[max(0, train_end_idx - 59), DATE_COL]
        test_start = df.loc[train_end_idx + 1, DATE_COL]
        test_end   = df.loc[train_end_idx + HORIZON, DATE_COL]

        windows.append({
            "window_id":   i + 1,
            "train_start": min_date,
            "train_end":   train_end,
            "val_start":   val_start,
            "test_start":  test_start,
            "test_end":    test_end,
        })

    return windows


# ── BACKTESTER ───────────────────────────────────────────────────────────────

class RollingBacktester:

    def __init__(self, models: list[str] = None):
        self.models  = models or list(MODEL_REGISTRY.keys())
        self.results = []   # list of per-window per-model result dicts
        self._forecast_rows: list[pd.DataFrame] = []

    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        df[DATE_COL] = pd.to_datetime(df[DATE_COL])
        df = df.sort_values(DATE_COL).reset_index(drop=True)
        self._forecast_rows = []
        windows = build_windows(df)

        print(f"\n{'='*60}")
        print(f"  Rolling Backtest — {len(windows)} windows × {HORIZON}d horizon")
        print(f"  Models: {self.models}")
        print(f"{'='*60}\n")

        mlflow.set_experiment("anthropic_forecast_backtest")

        for w in windows:
            print(f"── Window {w['window_id']}/{len(windows)} "
                  f"[train: {w['train_start'].date()} → {w['train_end'].date()}] "
                  f"[test: {w['test_start'].date()} → {w['test_end'].date()}]")

            train_df = df[df[DATE_COL] <= w["train_end"]].copy()
            val_df   = df[
                (df[DATE_COL] >= w["val_start"]) &
                (df[DATE_COL] <= w["train_end"])
            ].copy()
            test_df  = df[
                (df[DATE_COL] >= w["test_start"]) &
                (df[DATE_COL] <= w["test_end"])
            ].copy()

            for model_name in self.models:
                self._run_model(
                    model_name, w, train_df, val_df, test_df
                )

        results_df = pd.DataFrame(self.results)
        return results_df

    def forecasts_long(self) -> pd.DataFrame:
        """Stacked predictions from all successful windows (for forecast store)."""
        if not self._forecast_rows:
            return pd.DataFrame(
                columns=["date", "y_pred", "y_actual", "model", "window_id"]
            )
        return pd.concat(self._forecast_rows, ignore_index=True)

    def forecasts_by_model(self) -> dict[str, pd.DataFrame]:
        """Per-model slices for `ForecastStore.write_forecasts`."""
        long = self.forecasts_long()
        if long.empty:
            return {}
        out = {}
        for m in long["model"].unique():
            out[str(m)] = long[long["model"] == m].reset_index(drop=True)
        return out

    def _run_model(
        self,
        model_name: str,
        window: dict,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
    ) -> None:

        factory = MODEL_REGISTRY.get(model_name)
        if factory is None:
            return
        model = factory()
        if model is None:
            print(f"    [{model_name}] not available — skipping")
            return

        try:
            with mlflow.start_run(
                run_name=f"{model_name}_w{window['window_id']}",
                nested=False,
            ):
                model.fit(train_df, val_df, log_mlflow=False)
                if model_name == "lgbm":
                    preds = model.predict(test_df, train_context=train_df)
                else:
                    preds = model.predict(test_df)

                actual    = preds["y_actual"].values
                predicted = preds["y_pred"].values
                metrics   = compute_metrics(actual, predicted)

                mlflow.log_metrics({
                    f"{model_name}_mape": metrics["mape"],
                    f"{model_name}_wape": metrics["wape"],
                    f"{model_name}_bias": metrics["bias"],
                })

                result = {
                    "window_id":   window["window_id"],
                    "train_end":   window["train_end"],
                    "test_start":  window["test_start"],
                    "test_end":    window["test_end"],
                    "model":       model_name,
                    "mape":        metrics["mape"],
                    "wape":        metrics["wape"],
                    "bias":        metrics["bias"],
                    "n_test_days": len(test_df),
                }
                self.results.append(result)

                fc = preds.copy()
                fc["window_id"] = window["window_id"]
                self._forecast_rows.append(fc)

                print(f"    [{model_name:8s}] "
                      f"MAPE={metrics['mape']*100:5.2f}%  "
                      f"WAPE={metrics['wape']*100:5.2f}%  "
                      f"Bias={metrics['bias']:+.3f}")

        except Exception as e:
            print(f"    [{model_name}] FAILED: {e}")


# ── LEADERBOARD ──────────────────────────────────────────────────────────────

def build_leaderboard(results_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate per-window results into a cross-methodology leaderboard.
    Ranks models by mean MAPE across all windows.
    """
    leaderboard = (
        results_df
        .groupby("model")
        .agg(
            mean_mape  = ("mape", "mean"),
            std_mape   = ("mape", "std"),
            mean_wape  = ("wape", "mean"),
            mean_bias  = ("bias", "mean"),
            n_windows  = ("window_id", "count"),
            best_mape  = ("mape", "min"),
            worst_mape = ("mape", "max"),
        )
        .reset_index()
        .sort_values("mean_mape")
        .reset_index(drop=True)
    )
    leaderboard.insert(0, "rank", leaderboard.index + 1)
    return leaderboard


def print_leaderboard(lb: pd.DataFrame) -> None:
    print(f"\n{'='*60}")
    print("  CROSS-METHODOLOGY ACCURACY LEADERBOARD")
    print(f"{'='*60}")
    print(f"{'Rank':<6}{'Model':<12}{'MAPE':>8}{'±Std':>8}"
          f"{'WAPE':>8}{'Bias':>8}{'Windows':>9}")
    print("-" * 60)
    for _, row in lb.iterrows():
        print(
            f"  {int(row['rank']):<4}"
            f"{row['model']:<12}"
            f"{row['mean_mape']*100:>7.2f}%"
            f"{row['std_mape']*100:>7.2f}%"
            f"{row['mean_wape']*100:>7.2f}%"
            f"{row['mean_bias']:>+8.3f}"
            f"{int(row['n_windows']):>8}"
        )
    print(f"{'='*60}\n")


def save_results(results_df: pd.DataFrame, leaderboard: pd.DataFrame) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    results_path     = RESULTS_DIR / "backtest_results.parquet"
    leaderboard_path = RESULTS_DIR / "leaderboard.parquet"
    lb_csv_path      = RESULTS_DIR / "leaderboard.csv"

    results_df.to_parquet(results_path, index=False)
    leaderboard.to_parquet(leaderboard_path, index=False)
    leaderboard.to_csv(lb_csv_path, index=False)

    print(f"  Saved:")
    print(f"    {results_path}")
    print(f"    {leaderboard_path}")
    print(f"    {lb_csv_path}")


# ── MAIN ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Rolling-window revenue backtest")
    parser.add_argument(
        "--models",
        default="lgbm,prophet,ets",
        help="Comma-separated: lgbm, prophet, ets, neural",
    )
    args = parser.parse_args()
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    df = pd.read_parquet(DATA_PATH)

    backtester  = RollingBacktester(models=models)
    results_df  = backtester.run(df)

    if results_df.empty:
        print("No backtest results — all models failed or no windows.")
    else:
        leaderboard = build_leaderboard(results_df)
        print_leaderboard(leaderboard)
        save_results(results_df, leaderboard)