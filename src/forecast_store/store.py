# src/forecast_store/store.py
"""
DuckDB Forecast Store.
Single source of truth for all model runs, backtest results,
causal incrementality outputs, and forward forecasts.
Downstream consumers (capacity planning, board reporting,
Streamlit dashboard) query this directly with SQL.
"""

import duckdb
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import json

# ── CONFIG ──────────────────────────────────────────────────────────────────

STORE_PATH = Path("data/forecast_store.duckdb")
STORE_PATH.parent.mkdir(parents=True, exist_ok=True)

# ── SCHEMA ───────────────────────────────────────────────────────────────────
#
# Tables:
#   forecasts          — all model predictions (backtest + forward)
#   backtest_results   — per-window per-model accuracy metrics
#   leaderboard        — aggregated accuracy leaderboard (cycle-over-cycle)
#   causal_results     — all incrementality estimates (DiD, BSTS, SynCtrl)
#   causal_comparison  — per-event cross-method summary
#   run_log            — metadata for every pipeline run
#
# ─────────────────────────────────────────────────────────────────────────────

DDL = """
CREATE TABLE IF NOT EXISTS forecasts (
    run_id          VARCHAR,
    run_ts          TIMESTAMP,
    model           VARCHAR,
    forecast_type   VARCHAR,    -- 'backtest' or 'forward'
    date            DATE,
    y_pred          DOUBLE,
    y_actual        DOUBLE,
    y_lower         DOUBLE,
    y_upper         DOUBLE,
    window_id       INTEGER,
    horizon_days    INTEGER,
    PRIMARY KEY (run_id, model, forecast_type, date)
);

CREATE TABLE IF NOT EXISTS backtest_results (
    run_id          VARCHAR,
    run_ts          TIMESTAMP,
    window_id       INTEGER,
    train_end       DATE,
    test_start      DATE,
    test_end        DATE,
    model           VARCHAR,
    mape            DOUBLE,
    wape            DOUBLE,
    bias            DOUBLE,
    n_test_days     INTEGER,
    PRIMARY KEY (run_id, window_id, model)
);

CREATE TABLE IF NOT EXISTS leaderboard (
    run_id          VARCHAR,
    run_ts          TIMESTAMP,
    rank            INTEGER,
    model           VARCHAR,
    mean_mape       DOUBLE,
    std_mape        DOUBLE,
    mean_wape       DOUBLE,
    mean_bias       DOUBLE,
    best_mape       DOUBLE,
    worst_mape      DOUBLE,
    n_windows       INTEGER,
    PRIMARY KEY (run_id, model)
);

CREATE TABLE IF NOT EXISTS causal_results (
    run_id          VARCHAR,
    run_ts          TIMESTAMP,
    event_name      VARCHAR,
    event_date      DATE,
    method          VARCHAR,    -- 'did', 'bsts', 'synthetic_control'
    lift_pct        DOUBLE,
    lift_abs        DOUBLE,
    ci_lower        DOUBLE,
    ci_upper        DOUBLE,
    cumulative_lift DOUBLE,
    p_value         DOUBLE,
    significant     BOOLEAN,
    extra_json      VARCHAR,    -- method-specific fields (weights, rmse, etc.)
    PRIMARY KEY (run_id, event_name, method)
);

CREATE TABLE IF NOT EXISTS causal_comparison (
    run_id          VARCHAR,
    run_ts          TIMESTAMP,
    event_name      VARCHAR,
    event_date      DATE,
    did_lift_pct    DOUBLE,
    bsts_lift_pct   DOUBLE,
    sc_lift_pct     DOUBLE,
    consensus_lift  DOUBLE,     -- median across methods
    consensus_ci_lower DOUBLE,
    consensus_ci_upper DOUBLE,
    all_significant BOOLEAN,
    PRIMARY KEY (run_id, event_name)
);

CREATE TABLE IF NOT EXISTS run_log (
    run_id          VARCHAR PRIMARY KEY,
    run_ts          TIMESTAMP,
    pipeline_stage  VARCHAR,    -- 'backtest', 'causal', 'forward', 'full'
    models_run      VARCHAR,    -- JSON array
    events_run      VARCHAR,    -- JSON array
    n_backtest_windows INTEGER,
    duration_seconds DOUBLE,
    notes           VARCHAR
);
"""


# ── CONNECTION ───────────────────────────────────────────────────────────────

class ForecastStore:

    def __init__(self, path: Path = STORE_PATH):
        self.path = path
        self.conn = duckdb.connect(str(path))
        self._init_schema()
        print(f"  [Store] Connected → {path}")

    def _init_schema(self) -> None:
        for stmt in DDL.strip().split(";"):
            stmt = stmt.strip()
            if stmt:
                self.conn.execute(stmt)

    def close(self) -> None:
        self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    # ── RUN ID ───────────────────────────────────────────────────────────────

    @staticmethod
    def new_run_id() -> str:
        return datetime.utcnow().strftime("run_%Y%m%d_%H%M%S")

    # ── WRITE: FORECASTS ─────────────────────────────────────────────────────

    def write_forecasts(
        self,
        df: pd.DataFrame,
        run_id: str,
        forecast_type: str = "backtest",
        horizon_days: int = 30,
    ) -> None:
        """
        df must have columns: date, y_pred, y_actual, model
        Optional: y_lower, y_upper, window_id
        """
        df = df.copy()
        df["run_id"]        = run_id
        df["run_ts"]        = datetime.utcnow()
        df["forecast_type"] = forecast_type
        df["horizon_days"]  = horizon_days

        for col in ["y_actual", "y_lower", "y_upper"]:
            if col not in df.columns:
                df[col] = None
        if "window_id" not in df.columns:
            df["window_id"] = None

        df["date"] = pd.to_datetime(df["date"]).dt.date

        self.conn.execute("""
            INSERT OR REPLACE INTO forecasts
            SELECT run_id, run_ts, model, forecast_type, date,
                   y_pred, y_actual, y_lower, y_upper, window_id, horizon_days
            FROM df
        """)
        print(f"  [Store] ✓ forecasts        → {len(df)} rows  ({run_id})")

    # ── WRITE: BACKTEST RESULTS ───────────────────────────────────────────────

    def write_backtest_results(
        self,
        df: pd.DataFrame,
        run_id: str,
    ) -> None:
        """df = output of RollingBacktester.run()"""
        df = df.copy()
        df["run_id"] = run_id
        df["run_ts"] = datetime.utcnow()

        for col in ["train_end", "test_start", "test_end"]:
            df[col] = pd.to_datetime(df[col]).dt.date

        self.conn.execute("""
            INSERT OR REPLACE INTO backtest_results
            SELECT run_id, run_ts, window_id, train_end, test_start,
                   test_end, model, mape, wape, bias, n_test_days
            FROM df
        """)
        print(f"  [Store] ✓ backtest_results → {len(df)} rows  ({run_id})")

    # ── WRITE: LEADERBOARD ────────────────────────────────────────────────────

    def write_leaderboard(
        self,
        df: pd.DataFrame,
        run_id: str,
    ) -> None:
        """df = output of build_leaderboard()"""
        df = df.copy()
        df["run_id"] = run_id
        df["run_ts"] = datetime.utcnow()

        self.conn.execute("""
            INSERT OR REPLACE INTO leaderboard
            SELECT run_id, run_ts, rank, model, mean_mape, std_mape,
                   mean_wape, mean_bias, best_mape, worst_mape, n_windows
            FROM df
        """)
        print(f"  [Store] ✓ leaderboard      → {len(df)} rows  ({run_id})")

    # ── WRITE: CAUSAL RESULTS ─────────────────────────────────────────────────

    def write_causal_results(
        self,
        df: pd.DataFrame,
        run_id: str,
        extra_cols: list[str] = None,
    ) -> None:
        """
        df = combined output of did, bsts, synthetic_control run_all()
        extra_cols = method-specific fields to serialize into extra_json
        """
        df = df.copy()
        df["run_id"] = run_id
        df["run_ts"] = datetime.utcnow()
        df["event_date"] = pd.to_datetime(df["event_date"]).dt.date

        # Serialize any extra method-specific fields into JSON
        base_cols = {
            "run_id", "run_ts", "event_name", "event_date", "method",
            "lift_pct", "lift_abs", "ci_lower", "ci_upper",
            "cumulative_lift", "p_value", "significant"
        }
        extra = [c for c in df.columns if c not in base_cols]
        if extra:
            df["extra_json"] = df[extra].apply(
                lambda row: json.dumps(row.to_dict()), axis=1
            )
        else:
            df["extra_json"] = None

        self.conn.execute("""
            INSERT OR REPLACE INTO causal_results
            SELECT run_id, run_ts, event_name, event_date, method,
                   lift_pct, lift_abs, ci_lower, ci_upper,
                   cumulative_lift, p_value, significant, extra_json
            FROM df
        """)
        print(f"  [Store] ✓ causal_results   → {len(df)} rows  ({run_id})")

    # ── WRITE: CAUSAL COMPARISON ──────────────────────────────────────────────

    def write_causal_comparison(
        self,
        did_df: pd.DataFrame,
        bsts_df: pd.DataFrame,
        sc_df: pd.DataFrame,
        run_id: str,
    ) -> None:
        """
        Build and store the per-event cross-method consensus table.
        consensus_lift = median(DiD, BSTS, SynCtrl) lift_pct per event.
        """
        events = did_df["event_name"].unique()
        rows   = []

        for event in events:
            d = did_df[did_df["event_name"] == event].iloc[0]
            b = bsts_df[bsts_df["event_name"] == event].iloc[0]
            s = sc_df[sc_df["event_name"] == event].iloc[0]

            lifts      = [d["lift_pct"], b["lift_pct"], s["lift_pct"]]
            ci_lowers  = [d["ci_lower"], b["ci_lower"], s["ci_lower"]]
            ci_uppers  = [d["ci_upper"], b["ci_upper"], s["ci_upper"]]

            rows.append({
                "run_id":            run_id,
                "run_ts":            datetime.utcnow(),
                "event_name":        event,
                "event_date":        pd.Timestamp(d["event_date"]).date(),
                "did_lift_pct":      d["lift_pct"],
                "bsts_lift_pct":     b["lift_pct"],
                "sc_lift_pct":       s["lift_pct"],
                "consensus_lift":    float(np.median(lifts)),
                "consensus_ci_lower": float(np.median(ci_lowers)),
                "consensus_ci_upper": float(np.median(ci_uppers)),
                "all_significant":   bool(
                    d["significant"] and b["significant"] and s["significant"]
                ),
            })

        comp_df = pd.DataFrame(rows)
        self.conn.execute("""
            INSERT OR REPLACE INTO causal_comparison
            SELECT run_id, run_ts, event_name, event_date,
                   did_lift_pct, bsts_lift_pct, sc_lift_pct,
                   consensus_lift, consensus_ci_lower, consensus_ci_upper,
                   all_significant
            FROM comp_df
        """)
        print(f"  [Store] ✓ causal_comparison → {len(comp_df)} rows  ({run_id})")

    # ── WRITE: RUN LOG ────────────────────────────────────────────────────────

    def write_run_log(
        self,
        run_id: str,
        pipeline_stage: str,
        models_run: list[str],
        events_run: list[str],
        n_backtest_windows: int,
        duration_seconds: float,
        notes: str = "",
    ) -> None:
        self.conn.execute("""
            INSERT OR REPLACE INTO run_log VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, [
            run_id,
            datetime.utcnow(),
            pipeline_stage,
            json.dumps(models_run),
            json.dumps(events_run),
            n_backtest_windows,
            duration_seconds,
            notes,
        ])
        print(f"  [Store] ✓ run_log           → {run_id}  ({pipeline_stage})")

    # ── READ: COMMON QUERIES ──────────────────────────────────────────────────

    def latest_leaderboard(self) -> pd.DataFrame:
        return self.conn.execute("""
            SELECT l.*
            FROM leaderboard l
            INNER JOIN (
                SELECT MAX(run_ts) AS latest_ts FROM leaderboard
            ) m ON l.run_ts = m.latest_ts
            ORDER BY rank
        """).df()

    def latest_causal_comparison(self) -> pd.DataFrame:
        return self.conn.execute("""
            SELECT c.*
            FROM causal_comparison c
            INNER JOIN (
                SELECT MAX(run_ts) AS latest_ts FROM causal_comparison
            ) m ON c.run_ts = m.latest_ts
            ORDER BY event_date
        """).df()

    def forecast_vs_actual(
        self,
        model: str = None,
        forecast_type: str = "backtest",
        run_id: str = None,
    ) -> pd.DataFrame:
        filters = [f"forecast_type = '{forecast_type}'"]
        if model:
            filters.append(f"model = '{model}'")
        if run_id:
            filters.append(f"run_id = '{run_id}'")
        where = " AND ".join(filters)

        return self.conn.execute(f"""
            SELECT date, model, y_pred, y_actual, y_lower, y_upper, window_id
            FROM forecasts
            WHERE {where}
            ORDER BY model, date
        """).df()

    def accuracy_over_time(self, model: str = None) -> pd.DataFrame:
        """MAPE per window per model — tracks improvement cycle-over-cycle."""
        where = "WHERE 1=1"
        if model:
            where += f" AND model = '{model}'"
        return self.conn.execute(f"""
            SELECT
                model,
                window_id,
                test_start,
                mape,
                wape,
                bias,
                AVG(mape) OVER (
                    PARTITION BY model
                    ORDER BY window_id
                    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                ) AS cumulative_avg_mape
            FROM backtest_results
            {where}
            ORDER BY model, window_id
        """).df()

    def causal_by_event(self, event_name: str) -> pd.DataFrame:
        """All three method estimates for a single launch event."""
        return self.conn.execute(f"""
            SELECT method, lift_pct, lift_abs, ci_lower, ci_upper,
                   cumulative_lift, p_value, significant
            FROM causal_results
            WHERE event_name = '{event_name}'
            ORDER BY method
        """).df()

    def run_history(self) -> pd.DataFrame:
        return self.conn.execute("""
            SELECT run_id, run_ts, pipeline_stage,
                   models_run, n_backtest_windows, duration_seconds, notes
            FROM run_log
            ORDER BY run_ts DESC
        """).df()

    def query(self, sql: str) -> pd.DataFrame:
        """Raw SQL access — for capacity planning & board reporting queries."""
        return self.conn.execute(sql).df()

    # ── PRINT STORE SUMMARY ───────────────────────────────────────────────────

    def summary(self) -> None:
        tables = [
            "forecasts", "backtest_results", "leaderboard",
            "causal_results", "causal_comparison", "run_log"
        ]
        print(f"\n{'='*55}")
        print(f"  Forecast Store: {self.path}")
        print(f"{'='*55}")
        for t in tables:
            try:
                n = self.conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                print(f"  {t:<25} {n:>6} rows")
            except Exception:
                print(f"  {t:<25}  (empty)")
        print(f"{'='*55}\n")


# ── PIPELINE WRITER ───────────────────────────────────────────────────────────
# Convenience function: wire all outputs into the store in one call.

def write_full_pipeline(
    backtest_results_df: pd.DataFrame,
    leaderboard_df: pd.DataFrame,
    did_df: pd.DataFrame | None = None,
    bsts_df: pd.DataFrame | None = None,
    sc_df: pd.DataFrame | None = None,
    forecast_dfs: dict[str, pd.DataFrame] = None,   # {model_name: pred_df}
    notes: str = "",
    store_path: Path = STORE_PATH,
) -> str:
    import time
    t0     = time.time()
    run_id = ForecastStore.new_run_id()

    causal_complete = (
        did_df is not None and bsts_df is not None and sc_df is not None
        and len(did_df) > 0 and len(bsts_df) > 0 and len(sc_df) > 0
    )
    n_win = 0
    if len(backtest_results_df) > 0 and "window_id" in backtest_results_df.columns:
        n_win = int(backtest_results_df["window_id"].max())

    with ForecastStore(store_path) as store:

        # Backtest results + leaderboard
        store.write_backtest_results(backtest_results_df, run_id)
        store.write_leaderboard(leaderboard_df, run_id)

        # Individual model forecasts
        if forecast_dfs:
            for _model_name, pred_df in forecast_dfs.items():
                store.write_forecasts(pred_df, run_id, forecast_type="backtest")

        # Causal results — all three methods
        if causal_complete:
            combined_causal = pd.concat([did_df, bsts_df, sc_df], ignore_index=True)
            store.write_causal_results(combined_causal, run_id)
            store.write_causal_comparison(did_df, bsts_df, sc_df, run_id)

        # Run log
        duration = time.time() - t0
        events_run = (
            did_df["event_name"].drop_duplicates().tolist()
            if causal_complete
            else []
        )
        store.write_run_log(
            run_id          = run_id,
            pipeline_stage  = "full" if causal_complete else "backtest",
            models_run      = leaderboard_df["model"].tolist() if len(leaderboard_df) else [],
            events_run      = events_run,
            n_backtest_windows = n_win,
            duration_seconds   = duration,
            notes           = notes
                + ("" if causal_complete else " [causal skipped — incomplete or failed]"),
        )

        store.summary()

    return run_id


# ── STANDALONE RUN ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import numpy as np

    print("\n[Store] Smoke test — writing synthetic outputs...\n")
    run_id = ForecastStore.new_run_id()

    # Minimal synthetic DataFrames to validate schema
    dates = pd.date_range("2023-01-01", periods=30)

    forecast_df = pd.DataFrame({
        "date":     dates,
        "y_pred":   np.random.uniform(1e6, 2e6, 30),
        "y_actual": np.random.uniform(1e6, 2e6, 30),
        "model":    "lgbm",
        "window_id": 1,
    })

    backtest_df = pd.DataFrame({
        "window_id":   [1, 2],
        "train_end":   ["2023-01-31", "2023-02-28"],
        "test_start":  ["2023-02-01", "2023-03-01"],
        "test_end":    ["2023-03-02", "2023-03-31"],
        "model":       ["lgbm", "lgbm"],
        "mape":        [0.042, 0.038],
        "wape":        [0.039, 0.035],
        "bias":        [0.008, -0.003],
        "n_test_days": [30, 30],
    })

    leaderboard_df = pd.DataFrame({
        "rank": [1], "model": ["lgbm"],
        "mean_mape": [0.040], "std_mape": [0.003],
        "mean_wape": [0.037], "mean_bias": [0.002],
        "best_mape": [0.038], "worst_mape": [0.042],
        "n_windows": [2],
    })

    causal_base = {
        "event_name": ["claude_2_release", "api_price_reduction", "enterprise_tier_launch"],
        "event_date": ["2023-03-15", "2023-09-01", "2024-04-10"],
        "lift_pct":   [0.34, 0.21, 0.27],
        "lift_abs":   [120000, 75000, 95000],
        "ci_lower":   [0.28, 0.16, 0.21],
        "ci_upper":   [0.40, 0.26, 0.33],
        "cumulative_lift": [7200000, 4500000, 5700000],
        "p_value":    [0.001, 0.003, 0.002],
        "significant": [True, True, True],
    }
    did_df  = pd.DataFrame({**causal_base, "method": "did"})
    bsts_df = pd.DataFrame({**causal_base, "method": "bsts"})
    sc_df   = pd.DataFrame({**causal_base, "method": "synthetic_control"})

    with ForecastStore() as store:
        store.write_forecasts(forecast_df, run_id)
        store.write_backtest_results(backtest_df, run_id)
        store.write_leaderboard(leaderboard_df, run_id)
        store.write_causal_results(pd.concat([did_df, bsts_df, sc_df]), run_id)
        store.write_causal_comparison(did_df, bsts_df, sc_df, run_id)
        store.write_run_log(run_id, "full", ["lgbm"], list(causal_base["event_name"]), 2, 12.4)
        store.summary()

        print("Latest leaderboard:")
        print(store.latest_leaderboard().to_string(index=False))

        print("\nLatest causal comparison:")
        print(store.latest_causal_comparison().to_string(index=False))

        print("\nRaw SQL query — top forecasts:")
        print(store.query(
            "SELECT date, model, y_pred, y_actual FROM forecasts LIMIT 5"
        ).to_string(index=False))