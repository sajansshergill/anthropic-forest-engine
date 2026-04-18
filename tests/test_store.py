import tempfile
from pathlib import Path

import pandas as pd

from src.forecast_store.store import ForecastStore


def test_store_roundtrip():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "t.duckdb"
        run_id = ForecastStore.new_run_id()
        df = pd.DataFrame(
            {
                "date": pd.date_range("2023-01-01", periods=5),
                "y_pred": [1.0, 2, 3, 4, 5],
                "y_actual": [1.1, 2, 3, 4, 5],
                "model": "x",
            }
        )
        with ForecastStore(p) as s:
            s.write_forecasts(df, run_id)
            out = s.forecast_vs_actual(model="x")
        assert len(out) == 5


def test_accuracy_over_time_filter():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "t.duckdb"
        bt = pd.DataFrame(
            {
                "window_id": [1],
                "train_end": ["2023-01-31"],
                "test_start": ["2023-02-01"],
                "test_end": ["2023-02-28"],
                "model": "m",
                "mape": [0.1],
                "wape": [0.1],
                "bias": [0.0],
                "n_test_days": [28],
            }
        )
        with ForecastStore(p) as s:
            s.write_backtest_results(bt, "r1")
            q = s.accuracy_over_time(model="m")
        assert len(q) == 1
