import numpy as np
import pandas as pd

from src.backtesting.rolling_backtest import build_leaderboard, compute_metrics


def test_metrics_sanity():
    actual = np.array([100.0, 200.0, 300.0])
    pred = np.array([110.0, 190.0, 310.0])
    m = compute_metrics(actual, pred)
    assert 0 < m["mape"] < 1
    assert m["wape"] > 0
    assert isinstance(m["bias"], float)


def test_leaderboard_ranking():
    results = pd.DataFrame(
        {
            "window_id": [1, 1, 2, 2],
            "model": ["a", "b", "a", "b"],
            "mape": [0.1, 0.05, 0.11, 0.06],
            "wape": [0.1, 0.05, 0.11, 0.06],
            "bias": [0.0, 0.0, 0.0, 0.0],
        }
    )
    lb = build_leaderboard(results)
    assert lb.iloc[0]["model"] == "b"
    assert lb.iloc[0]["rank"] == 1
