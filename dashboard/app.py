# dashboard/app.py
"""Streamlit dashboard: forecasts, leaderboard, incrementality, SQL explorer, memo."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import altair as alt
import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.forecast_store.store import STORE_PATH, ForecastStore

st.set_page_config(
    page_title="AnthropicForecast",
    layout="wide",
    initial_sidebar_state="expanded",
)

_CODEABLE_CSS = """
<style>
  /* Layout: reduce wasted vertical space and center content */
  .block-container {
    padding-top: 1.4rem;
    padding-bottom: 2.2rem;
    max-width: 1260px;
  }

  .stApp {
    background: radial-gradient(1200px 800px at 20% 0%, rgba(110, 231, 183, 0.08), transparent 55%),
                radial-gradient(1200px 800px at 80% 10%, rgba(99, 102, 241, 0.10), transparent 55%),
                linear-gradient(180deg, rgba(3, 7, 18, 1) 0%, rgba(2, 6, 23, 1) 40%, rgba(2, 6, 23, 1) 100%);
    color: rgba(226, 232, 240, 1);
  }
  html, body, [class*="css"]  {
    font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial;
  }
  header, footer { visibility: hidden; }

  code, pre, textarea, .stTextInput input {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace !important;
  }

  section[data-testid="stSidebar"] {
    background: rgba(2, 6, 23, 0.72);
    border-right: 1px solid rgba(148, 163, 184, 0.14);
  }

  button[data-baseweb="tab"] {
    background: rgba(15, 23, 42, 0.55);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 10px;
    margin-right: 8px;
    padding: 8px 12px;
  }
  button[data-baseweb="tab"][aria-selected="true"] {
    border-color: rgba(110, 231, 183, 0.55);
    background: rgba(15, 23, 42, 0.85);
  }

  [data-testid="stDataFrame"] {
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-radius: 12px;
    overflow: hidden;
  }

  .codeable-card {
    background: linear-gradient(180deg, rgba(15, 23, 42, 0.72), rgba(15, 23, 42, 0.52));
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 14px;
    padding: 14px 14px 12px 14px;
    box-shadow: 0 10px 30px rgba(0,0,0,0.22);
  }
  .codeable-kicker {
    font-size: 12px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: rgba(148, 163, 184, 0.95);
    margin-bottom: 8px;
  }
  .codeable-hero {
    font-size: 22px;
    font-weight: 700;
    margin: 0;
  }
  .codeable-sub {
    font-size: 12px;
    color: rgba(148, 163, 184, 0.95);
    margin-top: 6px;
  }

  /* Charts: subtle surface */
  [data-testid="stChart"] {
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-radius: 12px;
    padding: 8px;
    background: rgba(2, 6, 23, 0.25);
  }

  /* SQL editor: white theme (dev-console style) */
  div[data-testid="stTextArea"] textarea {
    background: rgba(255, 255, 255, 0.98) !important;
    color: rgba(15, 23, 42, 1) !important;
    border: 1px solid rgba(203, 213, 225, 1) !important;
    border-radius: 12px !important;
    box-shadow: 0 10px 30px rgba(0,0,0,0.18) !important;
  }
  div[data-testid="stTextArea"] label {
    color: rgba(226, 232, 240, 0.9) !important;
  }
</style>
"""


def _sql_single_value(store: ForecastStore, sql: str, default=None):
    try:
        df = store.query(sql)
        if df is None or df.empty:
            return default
        return df.iloc[0, 0]
    except Exception:
        return default


def _card(kicker: str, hero: str, sub: str = "") -> None:
    st.markdown(
        f"""
<div class="codeable-card">
  <div class="codeable-kicker">{kicker}</div>
  <div class="codeable-hero">{hero}</div>
  <div class="codeable-sub">{sub}</div>
</div>
""",
        unsafe_allow_html=True,
    )


def _forecast_chart(fc: pd.DataFrame) -> alt.Chart:
    df = fc.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")

    base = alt.Chart(df).encode(
        x=alt.X("date:T", axis=alt.Axis(title=None, labelColor="#94a3b8", tickColor="#334155")),
    )

    actual = base.mark_line(color="#e2e8f0", strokeWidth=2, opacity=0.95).encode(
        y=alt.Y("y_actual:Q", axis=alt.Axis(title=None, labelColor="#94a3b8", gridColor="#1f2937")),
        tooltip=[
            alt.Tooltip("date:T", title="date"),
            alt.Tooltip("y_actual:Q", title="actual", format=",.0f"),
        ],
    )

    pred = base.mark_line(color="#60a5fa", strokeWidth=2, opacity=0.95).encode(
        y="y_pred:Q",
        tooltip=[
            alt.Tooltip("date:T", title="date"),
            alt.Tooltip("y_pred:Q", title="pred", format=",.0f"),
        ],
    )

    band = None
    if "y_lower" in df.columns and "y_upper" in df.columns and df["y_lower"].notna().any():
        band = base.mark_area(color="#60a5fa", opacity=0.15).encode(
            y="y_lower:Q",
            y2="y_upper:Q",
        )

    nearest = alt.selection_point(nearest=True, on="mouseover", fields=["date"], empty=False)
    points = (
        base.mark_point(size=35, filled=True, color="#a7f3d0", opacity=0.9)
        .encode(y="y_pred:Q")
        .add_params(nearest)
        .transform_filter(nearest)
    )
    rule = base.mark_rule(color="#334155").transform_filter(nearest)

    return (
        alt.layer(*(c for c in [band, actual, pred, rule, points] if c is not None))
        .properties(height=360)
        .configure_view(strokeOpacity=0)
        .configure(background="transparent")
    )


def _bootstrap_demo_store(path: Path) -> None:
    """
    Create a tiny demo DuckDB store so the dashboard is usable by default
    in fresh deployments (e.g. Docker/Streamlit Cloud) where `data/` isn't present.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    run_id = ForecastStore.new_run_id()

    dates = pd.date_range("2023-01-01", periods=90, freq="D")
    rng_a = np.random.default_rng(42)
    rng_p = np.random.default_rng(7)
    y_actual = np.cumsum(rng_a.normal(0, 1200, len(dates))) + 15000
    y_pred = y_actual + rng_p.normal(0, 900, len(dates))

    forecasts = pd.DataFrame(
        {
            "date": dates,
            "y_pred": y_pred,
            "y_actual": y_actual,
            "model": "demo_lgbm",
            "window_id": 1,
        }
    )

    backtest = pd.DataFrame(
        {
            "window_id": [1],
            "train_end": ["2022-12-31"],
            "test_start": ["2023-01-01"],
            "test_end": ["2023-03-31"],
            "model": ["demo_lgbm"],
            "mape": [0.12],
            "wape": [0.11],
            "bias": [0.01],
            "n_test_days": [len(dates)],
        }
    )

    leaderboard = pd.DataFrame(
        {
            "rank": [1],
            "model": ["demo_lgbm"],
            "mean_mape": [0.12],
            "std_mape": [0.00],
            "mean_wape": [0.11],
            "mean_bias": [0.01],
            "best_mape": [0.12],
            "worst_mape": [0.12],
            "n_windows": [1],
        }
    )

    # Minimal causal placeholder (so Incrementality isn't empty)
    causal = pd.DataFrame(
        {
            "event_name": ["demo_launch"],
            "event_date": ["2023-02-15"],
            "method": ["did"],
            "lift_pct": [0.05],
            "lift_abs": [750.0],
            "ci_lower": [0.01],
            "ci_upper": [0.09],
            "cumulative_lift": [45000.0],
            "p_value": [0.04],
            "significant": [True],
        }
    )

    with ForecastStore(path) as store:
        store.write_forecasts(forecasts, run_id, forecast_type="backtest", horizon_days=30)
        store.write_backtest_results(backtest, run_id)
        store.write_leaderboard(leaderboard, run_id)
        store.write_causal_results(causal, run_id)

        # Also insert a matching row into causal_comparison
        store.conn.execute(
            """
            INSERT OR REPLACE INTO causal_comparison
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                run_id,
                pd.Timestamp.utcnow(),
                "demo_launch",
                pd.Timestamp("2023-02-15").date(),
                0.05,
                0.05,
                0.05,
                0.05,
                0.01,
                0.09,
                True,
            ],
        )

        store.write_run_log(
            run_id=run_id,
            pipeline_stage="demo",
            models_run=["demo_lgbm"],
            events_run=["demo_launch"],
            n_backtest_windows=1,
            duration_seconds=0.0,
            notes="Auto-bootstrapped demo store (no data found).",
        )


def main() -> None:
    st.markdown(_CODEABLE_CSS, unsafe_allow_html=True)
    st.markdown("### AnthropicForecast")
    st.caption("Revenue intelligence console — fast, dark, and queryable.")

    st.sidebar.markdown("### Controls")
    store_path = st.sidebar.text_input("DuckDB store path", value=str(STORE_PATH))
    if not Path(store_path).exists():
        st.info(f"No database at `{store_path}` — creating demo data so the app runs by default.")
        with st.spinner("Bootstrapping demo DuckDB store…"):
            _bootstrap_demo_store(Path(store_path))
        st.rerun()

    with ForecastStore(Path(store_path)) as store:
        latest_run_id = _sql_single_value(
            store,
            "SELECT run_id FROM run_log ORDER BY run_ts DESC LIMIT 1",
            default="—",
        )
        latest_run_ts = _sql_single_value(
            store,
            "SELECT CAST(run_ts AS VARCHAR) AS run_ts FROM run_log ORDER BY run_ts DESC LIMIT 1",
            default="—",
        )
        n_forecasts = _sql_single_value(store, "SELECT COUNT(*) FROM forecasts", default=0)
        n_events = _sql_single_value(store, "SELECT COUNT(*) FROM causal_comparison", default=0)

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            _card("Latest run", str(latest_run_id), str(latest_run_ts))
        with c2:
            _card("Forecast rows", f"{int(n_forecasts):,}", "backtests + forward")
        with c3:
            _card("Launch summaries", f"{int(n_events):,}", "causal_comparison")
        with c4:
            lb = store.latest_leaderboard()
            if lb is not None and not lb.empty:
                best = lb.iloc[0]
                _card("Best model (MAPE)", str(best["model"]), f"{best['mean_mape']*100:.2f}% mean MAPE")
            else:
                _card("Best model (MAPE)", "—", "no leaderboard yet")

        st.divider()

        tab_fc, tab_lb, tab_causal, tab_sql, tab_memo = st.tabs(
            ["Forecast", "Leaderboard", "Incrementality", "SQL", "Exec memo"]
        )

        with tab_fc:
            st.markdown("### Forecast vs actuals")
            st.caption("Backtest traces from the DuckDB `forecasts` table.")

            runs = store.query("SELECT run_id, run_ts, pipeline_stage FROM run_log ORDER BY run_ts DESC")
            run_labels = ["latest"] + (
                runs["run_id"].tolist() if runs is not None and not runs.empty else []
            )
            c_run, c_model, c_rows = st.columns([2.2, 1.4, 1.0])
            with c_run:
                selected_run = st.selectbox("Run", options=run_labels, index=0)
            run_id = None if selected_run == "latest" else selected_run

            models_df = store.query("SELECT DISTINCT model FROM forecasts ORDER BY 1")
            models = models_df["model"].tolist() if models_df is not None and not models_df.empty else []
            with c_model:
                pick = st.selectbox("Model", models if models else ["—"])
            with c_rows:
                show_rows = st.toggle("Rows", value=False)

            if models:
                fc = store.forecast_vs_actual(model=pick, forecast_type="backtest", run_id=run_id)
                if fc.empty:
                    st.info("No forecast rows for that selection.")
                else:
                    fc = fc.copy()
                    fc["date"] = pd.to_datetime(fc["date"])
                    st.altair_chart(_forecast_chart(fc), use_container_width=True)
                    if show_rows:
                        st.dataframe(fc, use_container_width=True, height=360)

        with tab_lb:
            st.markdown("### Accuracy leaderboard")
            st.caption("Aggregated across rolling windows; ranked by mean MAPE.")

            lb = store.latest_leaderboard()
            if lb is None or lb.empty:
                st.info("No leaderboard runs yet.")
            else:
                show_cols = [
                    c
                    for c in [
                        "rank",
                        "model",
                        "mean_mape",
                        "std_mape",
                        "mean_wape",
                        "mean_bias",
                        "n_windows",
                    ]
                    if c in lb.columns
                ]
                view = lb[show_cols].copy()
                for col in ["mean_mape", "std_mape", "mean_wape"]:
                    if col in view.columns:
                        view[col] = view[col].map(lambda x: float(x) * 100.0)
                st.dataframe(
                    view,
                    use_container_width=True,
                    height=360,
                    column_config={
                        "mean_mape": st.column_config.NumberColumn("mean_mape (%)", format="%.2f"),
                        "std_mape": st.column_config.NumberColumn("std_mape (%)", format="%.2f"),
                        "mean_wape": st.column_config.NumberColumn("mean_wape (%)", format="%.2f"),
                        "mean_bias": st.column_config.NumberColumn("mean_bias", format="%.3f"),
                    },
                )

        with tab_causal:
            st.markdown("### Launch incrementality")
            st.caption("Consensus is the median lift across DiD, BSTS, and Synthetic Control.")

            cc = store.latest_causal_comparison()
            if cc is None or cc.empty:
                st.info("No causal comparison yet (run full pipeline with causal methods).")
            else:
                cc = cc.copy()
                cc["event_date"] = pd.to_datetime(cc["event_date"]).dt.date
                st.dataframe(
                    cc,
                    use_container_width=True,
                    height=320,
                    column_config={
                        "consensus_lift": st.column_config.NumberColumn("consensus_lift", format="%.3f"),
                        "consensus_ci_lower": st.column_config.NumberColumn("ci_low", format="%.3f"),
                        "consensus_ci_upper": st.column_config.NumberColumn("ci_high", format="%.3f"),
                    },
                )

                events = cc["event_name"].tolist()
                picked_event = st.selectbox("Inspect event", options=events, index=0)
                details = store.causal_by_event(picked_event)
                if details is not None and not details.empty:
                    st.markdown("#### Method breakdown")
                    st.dataframe(details, use_container_width=True, height=220)

        with tab_sql:
            st.markdown("### SQL explorer")
            st.caption("Run ad-hoc queries directly against the DuckDB forecast store.")

            default_sql = """\
SELECT
  model,
  AVG(mape) AS avg_mape
FROM backtest_results
GROUP BY 1
ORDER BY 2 ASC
LIMIT 20;
"""
            sql = st.text_area("Query", value=default_sql, height=180)
            c_run, c_limit = st.columns([1, 1])
            with c_limit:
                limit = st.number_input("Row cap", min_value=50, max_value=5000, value=500, step=50)
            with c_run:
                run = st.button("Run query", type="primary")

            if run:
                try:
                    cleaned = (sql or "").strip()
                    if not cleaned:
                        st.warning("Query is empty.")
                        return
                    df = store.query(cleaned)
                    if df is None:
                        st.warning("No result returned.")
                    else:
                        st.dataframe(df.head(int(limit)), use_container_width=True, height=420)
                except Exception as e:
                    st.error(f"Query failed: {e}")

        with tab_memo:
            try:
                from src.memo import claude_memo as memo_mod

                st.markdown("### Exec memo")
                st.caption(
                    "Uses the latest leaderboard + causal snapshot. If `ANTHROPIC_API_KEY` is missing, shows the offline prompt."
                )
                if st.button("Generate memo", type="primary"):
                    with st.spinner("Drafting…"):
                        text = memo_mod.generate_memo(store_path=Path(store_path))
                    st.markdown(text)
            except Exception as e:
                st.error(f"Memo unavailable: {e}")


if __name__ == "__main__":
    main()
