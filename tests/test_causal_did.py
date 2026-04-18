import pandas as pd

from src.causal.did_model import run_did


def test_did_smoke():
    dates = pd.date_range("2023-01-01", periods=120, freq="D")
    df = pd.DataFrame(
        {
            "date": dates,
            "cohort_a_revenue": 1000.0 + (dates.dayofyear % 7) * 10,
            "cohort_c_revenue": 800.0 + (dates.dayofyear % 7) * 8,
        }
    )
    ev = {"name": "test_event", "date": "2023-03-15"}
    r = run_did(df, ev, window_days=30)
    assert r.method == "did"
    assert r.event_name == "test_event"
    assert hasattr(r, "cumulative_lift")
