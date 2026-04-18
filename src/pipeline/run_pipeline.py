# src/pipeline/run_pipeline.py
"""
End-to-end pipeline: synthetic data (optional), DuckDB feature layer, rolling backtest,
incrementality (DiD / BSTS / synthetic control), and DuckDB forecast store.
Run from repo root:  python -m src.pipeline.run_pipeline
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import pandas as pd

DATA_RAW = Path("data/raw/revenue_timeseries.parquet")
FEATURE_DB = Path("data/features/revenue_features.duckdb")


def _ensure_raw_data(simulate: bool) -> None:
    if DATA_RAW.exists():
        return
    if not simulate:
        raise FileNotFoundError(
            f"Missing {DATA_RAW}. Run `make simulate` or pass --simulate."
        )
    from src.simulation.generate_revenue import generate, save

    df, event_log = generate()
    save(df, event_log)


def _run_causal(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    from src.causal.did_model import run_all as did_run
    from src.causal.synthetic_control import run_all as sc_run

    _, did_df = did_run(df)
    _, sc_df = sc_run(df)

    bsts_df = pd.DataFrame()
    try:
        from src.causal.bsts_model import run_all as bsts_run

        _, bsts_df = bsts_run(df)
    except Exception as e:
        print(f"[Pipeline] BSTS unavailable or failed ({e}) — causal bundle incomplete.")

    return did_df, bsts_df, sc_df


def main() -> None:
    parser = argparse.ArgumentParser(description="AnthropicForecast full pipeline")
    parser.add_argument(
        "--models",
        default="lgbm,prophet,ets",
        help="Comma-separated forecasters for rolling backtest.",
    )
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Generate synthetic revenue if data/raw/revenue_timeseries.parquet is missing.",
    )
    parser.add_argument(
        "--skip-features",
        action="store_true",
        help="Skip building the DuckDB feature layer.",
    )
    parser.add_argument(
        "--skip-causal",
        action="store_true",
        help="Skip DiD / BSTS / synthetic control.",
    )
    parser.add_argument(
        "--skip-store",
        action="store_true",
        help="Skip writing the DuckDB forecast store.",
    )
    args = parser.parse_args()

    t0 = time.time()
    _ensure_raw_data(simulate=args.simulate)

    if not args.skip_features:
        from src.features import feature_engineering as fe

        fe.build_feature_layer(DATA_RAW, FEATURE_DB)

    from src.backtesting.rolling_backtest import (
        RollingBacktester,
        build_leaderboard,
        print_leaderboard,
        save_results,
    )
    from src.forecast_store.store import write_full_pipeline

    df = pd.read_parquet(DATA_RAW)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    backtester = RollingBacktester(models=models)
    results_df = backtester.run(df)

    if results_df.empty:
        print("[Pipeline] No backtest rows — aborting store write.")
        return

    leaderboard = build_leaderboard(results_df)
    print_leaderboard(leaderboard)
    save_results(results_df, leaderboard)

    forecast_dfs = backtester.forecasts_by_model()

    did_df = bsts_df = sc_df = None
    if not args.skip_causal:
        did_df, bsts_df, sc_df = _run_causal(df)

    if not args.skip_store:
        notes = f"models={','.join(models)}"
        write_full_pipeline(
            backtest_results_df=results_df,
            leaderboard_df=leaderboard,
            did_df=did_df,
            bsts_df=bsts_df,
            sc_df=sc_df,
            forecast_dfs=forecast_dfs or None,
            notes=notes,
        )

    print(f"\n[Pipeline] Finished in {time.time() - t0:.1f}s\n")


if __name__ == "__main__":
    main()
