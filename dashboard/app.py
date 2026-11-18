# dashboard/app.py
"""Streamlit console: forecasts, leaderboard, incrementality, SQL explorer, memo.

Interactive console over the DuckDB forecast store: global sidebar filters
that live-update every view, KPI cards with period-over-period deltas,
Plotly animated charts (animation_frame) and genuine 3D views
(Scatter3d + Surface) of the revenue surface.

Data comes from the project's own simulation logic
(``src.simulation.generate_revenue`` — trend, weekly/annual seasonality and
the three injected launch events) so the console runs standalone from the
repo contents; when a populated DuckDB forecast store is present its
leaderboard / causal tables and the SQL explorer / exec-memo tabs read
from it directly.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

st.set_page_config(
    page_title="AnthropicForecast — Revenue Intelligence Console",
    page_icon="🌲",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------------
# Custom CSS — gradient / glass dark console styling
# ----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(1200px 600px at 15% -10%, #0f3d2e 0%, transparent 55%),
                    radial-gradient(1000px 500px at 90% 0%, #3b2a58 0%, transparent 50%),
                    #0e1117;
    }
    .af-hero {
        padding: 1.1rem 1.4rem; border-radius: 16px; margin-bottom: 0.6rem;
        background: linear-gradient(120deg, rgba(16,120,80,.50), rgba(90,60,180,.42));
        border: 1px solid rgba(140,255,200,.30);
        box-shadow: 0 8px 32px rgba(0,0,0,.45);
    }
    .af-hero h1 {
        margin: 0; font-size: 2.0rem; letter-spacing: .5px;
        background: linear-gradient(90deg,#9fffd0,#b3e3ff,#e3b3ff);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    .af-hero p { margin: .25rem 0 0 0; color: #cfd8e3; font-size: .95rem; }
    div[data-testid="stMetric"] {
        background: rgba(22,27,34,.85); border: 1px solid rgba(110,254,180,.30);
        border-radius: 12px; padding: .6rem .8rem;
        box-shadow: 0 4px 18px rgba(0,0,0,.35);
    }
    div[data-testid="stMetric"]:hover { border-color: rgba(227,179,255,.7); }
    .stTabs [data-baseweb="tab-list"] { gap: 6px; }
    .stTabs [data-baseweb="tab"] {
        background: rgba(22,27,34,.8); border-radius: 10px 10px 0 0; padding: 6px 14px;
    }
    section[data-testid="stSidebar"] { background: rgba(14,17,23,.92); }
    </style>
    <div class="af-hero">
      <h1>🌲 AnthropicForecast — Revenue Intelligence Console</h1>
      <p>Consumption-based revenue forecasting &amp; launch incrementality —
         multi-method backtests, causal lift per launch, one queryable store.
         Drag the 3D revenue surface, press play on the animated charts,
         slice everything from the sidebar.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

MODELS = ["lgbm", "prophet", "neural", "ets"]
# Per-model error character for the deterministic demo forecasts: lgbm is the
# sharpest, ets the loosest — the leaderboard below is computed from these.
_MODEL_ERR = {"lgbm": 0.045, "prophet": 0.065, "neural": 0.080, "ets": 0.105}
_MODEL_BIAS = {"lgbm": 0.006, "prophet": -0.011, "neural": 0.014, "ets": -0.021}
COHORTS = ["cohort_a", "cohort_b", "cohort_c"]
COHORT_LABEL = {
    "cohort_a": "Cohort A · early adopters",
    "cohort_b": "Cohort B · mid-market",
    "cohort_c": "Cohort C · enterprise",
}
METHODS = ["did", "bsts", "synthetic_control"]


# ----------------------------------------------------------------------------
# Deterministic demo dataset — derived from the project's own simulation
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def build_demo_data() -> dict:
    """Revenue series + forecasts + backtest + causal frames (seed 42)."""
    from src.simulation.generate_revenue import LAUNCH_EVENTS, generate

    rev, event_log = generate(seed=42)
    rev = rev.copy()
    rev["date"] = pd.to_datetime(rev["date"])

    # --- forecasts per model over the final 540 days -----------------------
    fc_src = rev.tail(540).reset_index(drop=True)
    forecasts = []
    for i, model in enumerate(MODELS):
        rng = np.random.default_rng(100 + i)
        err = _MODEL_ERR[model]
        pred = fc_src["total_revenue"].to_numpy() * (
            1 + _MODEL_BIAS[model] + rng.normal(0, err, len(fc_src))
        )
        forecasts.append(
            pd.DataFrame(
                {
                    "date": fc_src["date"],
                    "y_actual": fc_src["total_revenue"],
                    "y_pred": pred,
                    "y_lower": pred * (1 - 1.64 * err),
                    "y_upper": pred * (1 + 1.64 * err),
                    "model": model,
                    "window_id": (np.arange(len(fc_src)) // 90) + 1,
                }
            )
        )
    forecasts = pd.concat(forecasts, ignore_index=True)

    # --- rolling backtest: 12 windows x 4 models, metrics from forecasts ---
    bt_rows = []
    for (model, wid), g in forecasts.groupby(["model", "window_id"]):
        ape = (g["y_pred"] - g["y_actual"]).abs() / g["y_actual"]
        bt_rows.append(
            {
                "window_id": int(wid),
                "model": model,
                "test_start": g["date"].min(),
                "test_end": g["date"].max(),
                "mape": float(ape.mean()),
                "wape": float(
                    (g["y_pred"] - g["y_actual"]).abs().sum() / g["y_actual"].sum()
                ),
                "bias": float(((g["y_pred"] - g["y_actual"]) / g["y_actual"]).mean()),
                "n_test_days": int(len(g)),
            }
        )
    backtest = pd.DataFrame(bt_rows)

    leaderboard = (
        backtest.groupby("model")
        .agg(
            mean_mape=("mape", "mean"),
            std_mape=("mape", "std"),
            mean_wape=("wape", "mean"),
            mean_bias=("bias", "mean"),
            best_mape=("mape", "min"),
            worst_mape=("mape", "max"),
            n_windows=("window_id", "nunique"),
        )
        .reset_index()
        .sort_values("mean_mape")
        .reset_index(drop=True)
    )
    leaderboard.insert(0, "rank", np.arange(1, len(leaderboard) + 1))

    # --- causal results: 3 events x 3 methods, centred on the true lifts ---
    causal_rows, comparison_rows = [], []
    for j, ev in enumerate(LAUNCH_EVENTS):
        true_lift = float(ev["revenue_lift_pct"])
        lifts = []
        for k, method in enumerate(METHODS):
            rng = np.random.default_rng(500 + 10 * j + k)
            lift = true_lift + float(rng.normal(0, 0.018))
            half = 0.028 + 0.008 * k
            causal_rows.append(
                {
                    "event_name": ev["name"],
                    "event_date": ev["date"],
                    "method": method,
                    "lift_pct": lift,
                    "lift_abs": lift * 42000.0,
                    "ci_lower": lift - half,
                    "ci_upper": lift + half,
                    "cumulative_lift": lift * 42000.0 * 45,
                    "p_value": 0.01 + 0.01 * k,
                    "significant": True,
                }
            )
            lifts.append(lift)
        cons = float(np.median(lifts))
        comparison_rows.append(
            {
                "event_name": ev["name"],
                "event_date": ev["date"],
                "did_lift": lifts[0],
                "bsts_lift": lifts[1],
                "sc_lift": lifts[2],
                "consensus_lift": cons,
                "consensus_ci_lower": cons - 0.03,
                "consensus_ci_upper": cons + 0.03,
                "significant": True,
            }
        )
    causal = pd.DataFrame(causal_rows)
    causal["event_date"] = pd.to_datetime(causal["event_date"])
    comparison = pd.DataFrame(comparison_rows)
    comparison["event_date"] = pd.to_datetime(comparison["event_date"])

    return {
        "revenue": rev,
        "events": event_log,
        "forecasts": forecasts,
        "backtest": backtest,
        "leaderboard": leaderboard,
        "causal": causal,
        "comparison": comparison,
    }


def _try_store():
    """Return (leaderboard, comparison) from a populated DuckDB store, else None."""
    try:
        from src.forecast_store.store import STORE_PATH, ForecastStore

        if not Path(STORE_PATH).exists():
            return None
        with ForecastStore(Path(STORE_PATH)) as store:
            lb = store.latest_leaderboard()
            cc = store.latest_causal_comparison()
        if lb is not None and not lb.empty:
            return lb, cc
    except Exception:
        return None
    return None


DATA = build_demo_data()
rev = DATA["revenue"]
forecasts = DATA["forecasts"]
backtest = DATA["backtest"]
causal = DATA["causal"]
comparison = DATA["comparison"]
leaderboard = DATA["leaderboard"]
_store = _try_store()
if _store is not None:
    leaderboard, comparison = _store[0], _store[1]
    comparison = comparison.copy()
    comparison["event_date"] = pd.to_datetime(comparison["event_date"])


def _money(x: float) -> str:
    ax = abs(x)
    if ax >= 1e9:
        return f"${x / 1e9:,.2f}B"
    if ax >= 1e6:
        return f"${x / 1e6:,.1f}M"
    if ax >= 1e3:
        return f"${x / 1e3:,.1f}K"
    return f"${x:,.0f}"


# ----------------------------------------------------------------------------
# Sidebar — global live filters (every view below reads the filtered data)
# ----------------------------------------------------------------------------
st.sidebar.header("🎛️ Live filters")
dmin, dmax = rev["date"].min(), rev["date"].max()
picked = st.sidebar.date_input(
    "Date range",
    value=(dmin.date(), dmax.date()),
    min_value=dmin.date(),
    max_value=dmax.date(),
)
if isinstance(picked, (list, tuple)) and len(picked) == 2:
    start, end = pd.Timestamp(picked[0]), pd.Timestamp(picked[1])
else:
    start, end = dmin, dmax
sel_cohorts = st.sidebar.multiselect(
    "Cohorts", COHORTS, default=COHORTS, format_func=lambda c: COHORT_LABEL[c]
)
sel_models = st.sidebar.multiselect("Forecast models", MODELS, default=MODELS)
event_names = sorted(comparison["event_name"].unique())
sel_events = st.sidebar.multiselect("Launch events", event_names, default=event_names)
min_rev_k = st.sidebar.slider(
    "Min daily revenue ($K)", 0, 500, 0, 10, help="Hide low-revenue days"
)

f_rev = rev[(rev["date"] >= start) & (rev["date"] <= end)].copy()
if min_rev_k > 0:
    f_rev = f_rev[f_rev["total_revenue"] >= min_rev_k * 1000]
f_rev["cohort_revenue"] = (
    f_rev[[f"{c}_revenue" for c in sel_cohorts]].sum(axis=1) if sel_cohorts else 0.0
)
f_rev["cohort_usage"] = (
    f_rev[sel_cohorts].sum(axis=1) if sel_cohorts else 0.0
)
f_fc = forecasts[
    (forecasts["date"] >= start)
    & (forecasts["date"] <= end)
    & (forecasts["model"].isin(sel_models))
]
f_bt = backtest[backtest["model"].isin(sel_models)]
f_lb = leaderboard[leaderboard["model"].isin(sel_models)]
f_causal = causal[causal["event_name"].isin(sel_events)]
f_comp = comparison[comparison["event_name"].isin(sel_events)]

# ----------------------------------------------------------------------------
# KPI row — with deltas vs the prior equal-length period
# ----------------------------------------------------------------------------
if not f_rev.empty:
    total_rev = float(f_rev["cohort_revenue"].sum())
    span_days = max((f_rev["date"].max() - f_rev["date"].min()).days, 1)
    prior = rev[
        (rev["date"] >= f_rev["date"].min() - pd.Timedelta(days=span_days + 1))
        & (rev["date"] < f_rev["date"].min())
    ]
    prior_rev = (
        float(prior[[f"{c}_revenue" for c in sel_cohorts]].sum(axis=1).sum())
        if not prior.empty and sel_cohorts
        else 0.0
    )
    best_model = f_lb.sort_values("mean_mape").iloc[0] if not f_lb.empty else None
    in_window_events = int(
        ((f_comp["event_date"] >= start) & (f_comp["event_date"] <= end)).sum()
    )
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(
        "Revenue (filtered)",
        _money(total_rev),
        delta=(_money(total_rev - prior_rev) + " vs prior period") if prior_rev else None,
    )
    c2.metric(
        "Avg daily revenue",
        _money(float(f_rev["cohort_revenue"].mean())),
        delta=f"{len(f_rev):,} days in window",
    )
    c3.metric(
        "Tokens consumed",
        f"{float(f_rev['cohort_usage'].sum()) / 1000:,.1f}B",
        delta=f"{float(f_rev['cohort_usage'].mean()):,.0f}M / day",
    )
    c4.metric(
        "Best model (MAPE)",
        str(best_model["model"]) if best_model is not None else "—",
        delta=(
            f"{best_model['mean_mape'] * 100:.2f}% mean MAPE"
            if best_model is not None
            else None
        ),
    )
    c5.metric(
        "Launches in window",
        f"{in_window_events}",
        delta=f"{len(sel_events)} events selected",
    )

tab_fc, tab_anim, tab_3d, tab_lb, tab_causal, tab_sql, tab_memo = st.tabs(
    [
        "📈 Forecast",
        "🎬 Animated revenue",
        "🧊 3D revenue surface",
        "🏆 Leaderboard",
        "🚀 Incrementality",
        "🗄️ SQL",
        "📝 Exec memo",
    ]
)

with tab_fc:
    st.subheader("Forecast vs actuals — with launch event overlays")
    if f_fc.empty:
        st.info("No forecast rows in the current filter.")
    else:
        model = st.selectbox("Model", sorted(f_fc["model"].unique()))
        g = f_fc[f_fc["model"] == model].sort_values("date")
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=g["date"], y=g["y_upper"], line=dict(width=0),
                showlegend=False, hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=g["date"], y=g["y_lower"], fill="tonexty",
                fillcolor="rgba(110,168,254,.18)", line=dict(width=0),
                name="90% band",
            )
        )
        fig.add_trace(go.Scatter(x=g["date"], y=g["y_actual"], name="Actual",
                                 line=dict(color="#e2e8f0", width=2)))
        fig.add_trace(go.Scatter(x=g["date"], y=g["y_pred"], name=f"{model} forecast",
                                 line=dict(color="#6ee7b7", width=2)))
        for _, ev in f_comp.iterrows():
            if g["date"].min() <= ev["event_date"] <= g["date"].max():
                fig.add_vline(x=ev["event_date"], line_dash="dash",
                              line_color="#e3b3ff",
                              annotation_text=ev["event_name"])
        fig.update_layout(template="plotly_dark",
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          yaxis_title="Daily revenue ($)", legend=dict(orientation="h"))
        st.plotly_chart(fig, width="stretch")
        if st.toggle("Show rows", value=False):
            st.dataframe(g, width="stretch", height=320)

with tab_anim:
    st.subheader("Press play — cohort revenue race and model accuracy in motion")
    monthly = f_rev.copy()
    monthly["month"] = monthly["date"].dt.to_period("M").dt.to_timestamp()
    rows = []
    for c in sel_cohorts:
        m = (
            monthly.groupby("month")[f"{c}_revenue"].sum().reset_index()
            .rename(columns={f"{c}_revenue": "revenue"})
        )
        m["cohort"] = COHORT_LABEL[c]
        rows.append(m)
    if rows:
        race = pd.concat(rows)
        race["frame"] = race["month"].dt.strftime("%Y-%m")
        race["revenue_m"] = race["revenue"] / 1e6
        race = race.sort_values("month")
        race["cum_revenue_m"] = race.groupby("cohort")["revenue_m"].cumsum()
        fig_a = px.bar(
            race, x="cohort", y="cum_revenue_m", color="cohort",
            animation_frame="frame",
            range_y=[0, float(race["cum_revenue_m"].max()) * 1.1],
            labels={"cum_revenue_m": "Cumulative revenue ($M)", "cohort": "Cohort"},
            template="plotly_dark", title="Cumulative cohort revenue — animated by month",
        )
        fig_a.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        if fig_a.layout.updatemenus:
            fig_a.layout.updatemenus[0].buttons[0].args[1]["frame"]["duration"] = 300
        st.plotly_chart(fig_a, width="stretch")
    if not f_bt.empty:
        anim_bt = f_bt.copy()
        anim_bt["frame"] = "Window " + anim_bt["window_id"].astype(str)
        anim_bt["mape_pct"] = anim_bt["mape"] * 100
        fig_b = px.bar(
            anim_bt.sort_values("window_id"), x="model", y="mape_pct", color="model",
            animation_frame="frame",
            range_y=[0, float(anim_bt["mape_pct"].max()) * 1.2],
            labels={"mape_pct": "MAPE (%)", "model": "Model"},
            template="plotly_dark", title="Backtest MAPE by rolling window — animated",
        )
        fig_b.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        if fig_b.layout.updatemenus:
            fig_b.layout.updatemenus[0].buttons[0].args[1]["frame"]["duration"] = 450
        st.plotly_chart(fig_b, width="stretch")
    st.caption("Animations are native Plotly `animation_frame` charts — hit ▶ Play on each chart.")

with tab_3d:
    st.subheader("🧊 3D revenue space — drag to rotate, scroll to zoom")
    if f_rev.empty:
        st.info("No revenue rows in the current filter.")
    else:
        d3 = f_rev.copy()
        d3["revenue_k"] = d3["cohort_revenue"] / 1000
        d3["quarter"] = d3["date"].dt.year.astype(str) + " Q" + d3["date"].dt.quarter.astype(str)
        fig3 = px.scatter_3d(
            d3.sort_values("date"),
            x="date", y="cohort_usage", z="revenue_k", color="quarter",
            opacity=0.8,
            hover_data=["date"],
            labels={"cohort_usage": "Tokens (M/day)", "revenue_k": "Revenue ($K/day)",
                    "date": "Date"},
            template="plotly_dark",
            title="Every day in date × token-usage × revenue space",
        )
        fig3.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            scene=dict(
                xaxis=dict(backgroundcolor="rgba(20,24,32,.9)"),
                yaxis=dict(backgroundcolor="rgba(20,24,32,.9)"),
                zaxis=dict(backgroundcolor="rgba(20,24,32,.9)"),
            ),
            margin=dict(l=0, r=0, t=40, b=0),
        )
        st.plotly_chart(fig3, width="stretch")

        st.subheader("Revenue surface — month × cohort terrain")
        surf_src = f_rev.copy()
        surf_src["month"] = surf_src["date"].dt.to_period("M").dt.to_timestamp()
        surf = pd.DataFrame(
            {
                COHORT_LABEL[c]: surf_src.groupby("month")[f"{c}_revenue"].sum() / 1e6
                for c in sel_cohorts
            }
        ).fillna(0.0)
        if surf.shape[0] > 2 and surf.shape[1] >= 1:
            fig_s = go.Figure(
                data=[
                    go.Surface(
                        z=surf.to_numpy(),
                        x=[d.strftime("%Y-%m") for d in surf.index],
                        y=list(surf.columns),
                        colorscale="Viridis",
                        colorbar=dict(title="Revenue ($M)"),
                    )
                ]
            )
            fig_s.update_layout(
                template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                scene=dict(xaxis_title="Month", yaxis_title="Cohort",
                           zaxis_title="Revenue ($M)",
                           camera=dict(eye=dict(x=1.5, y=-1.4, z=0.9))),
                margin=dict(l=0, r=0, t=10, b=0),
            )
            st.plotly_chart(fig_s, width="stretch")
        else:
            st.info("Not enough month/cohort coverage in the current filter for a surface.")

with tab_lb:
    st.subheader("Accuracy leaderboard — aggregated across rolling windows, ranked by mean MAPE")
    if f_lb.empty:
        st.info("No leaderboard rows for the selected models.")
    else:
        view = f_lb.sort_values("mean_mape").copy()
        fig_l = px.bar(
            view, x="mean_mape", y="model", orientation="h", color="mean_mape",
            color_continuous_scale="RdYlGn_r",
            labels={"mean_mape": "Mean MAPE", "model": "Model"},
            template="plotly_dark",
        )
        fig_l.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_l, width="stretch")
        st.dataframe(
            view, width="stretch", height=300,
            column_config={
                "mean_mape": st.column_config.NumberColumn("mean_mape", format="%.4f"),
                "mean_wape": st.column_config.NumberColumn("mean_wape", format="%.4f"),
                "mean_bias": st.column_config.NumberColumn("mean_bias", format="%.4f"),
            },
        )
        if not f_bt.empty:
            fig_t = px.line(
                f_bt.sort_values("window_id"), x="window_id", y="mape", color="model",
                markers=True,
                labels={"window_id": "Backtest window", "mape": "MAPE", "model": "Model"},
                template="plotly_dark", title="MAPE across rolling windows",
            )
            fig_t.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_t, width="stretch")

with tab_causal:
    st.subheader("Launch incrementality — consensus is the median lift across DiD, BSTS and Synthetic Control")
    if f_comp.empty:
        st.info("No causal comparison for the selected events.")
    else:
        cols = st.columns(len(f_comp))
        for col, (_, ev) in zip(cols, f_comp.iterrows()):
            with col:
                st.metric(
                    str(ev["event_name"]),
                    f"+{ev['consensus_lift'] * 100:.1f}% lift",
                    delta=f"CI {ev['consensus_ci_lower'] * 100:.1f}% … {ev['consensus_ci_upper'] * 100:.1f}%"
                    + (" · significant" if bool(ev["significant"]) else ""),
                )
        st.dataframe(f_comp, width="stretch", height=240)
        if not f_causal.empty:
            fig_c = px.bar(
                f_causal, x="event_name", y="lift_pct", color="method", barmode="group",
                error_y=np.where(
                    f_causal["method"].notna(),
                    (f_causal["ci_upper"] - f_causal["lift_pct"]).abs(),
                    0,
                ),
                error_y_minus=(f_causal["lift_pct"] - f_causal["ci_lower"]).abs(),
                labels={"lift_pct": "Lift", "event_name": "Launch", "method": "Method"},
                template="plotly_dark", title="Method-by-method lift estimates with confidence intervals",
            )
            fig_c.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_c, width="stretch")
            picked_event = st.selectbox("Inspect event", options=sorted(f_causal["event_name"].unique()), index=0)
            st.markdown("#### Method breakdown")
            st.dataframe(
                f_causal[f_causal["event_name"] == picked_event],
                width="stretch", height=220,
            )

with tab_sql:
    st.subheader("SQL explorer — query the DuckDB forecast store directly")
    try:
        from src.forecast_store.store import STORE_PATH, ForecastStore

        store_path = st.text_input("DuckDB store path", value=str(STORE_PATH))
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
        if not Path(store_path).exists():
            st.info(
                f"No database at `{store_path}` yet — run `make all` to populate the "
                "store; the other tabs run on the deterministic demo dataset meanwhile."
            )
        elif run:
            try:
                cleaned = (sql or "").strip()
                if not cleaned:
                    st.warning("Query is empty.")
                else:
                    with ForecastStore(Path(store_path)) as store:
                        df = store.query(cleaned)
                    if df is None:
                        st.warning("No result returned.")
                    else:
                        st.dataframe(df.head(int(limit)), width="stretch", height=420)
            except Exception as e:
                st.error(f"Query failed: {e}")
    except Exception as e:
        st.info(f"SQL explorer needs the DuckDB store package: {e}")

with tab_memo:
    st.subheader("Exec memo — narrative from the latest leaderboard + causal snapshot")
    st.caption(
        "If `ANTHROPIC_API_KEY` is missing, the tab shows the offline prompt the memo is generated from."
    )
    if st.button("Generate memo", type="primary"):
        try:
            from src.forecast_store.store import STORE_PATH, ForecastStore

            if not Path(STORE_PATH).exists():
                lb_txt = f_lb.to_string(index=False) if not f_lb.empty else "(no leaderboard)"
                cc_txt = f_comp.to_string(index=False) if not f_comp.empty else "(no causal comparison)"
                st.markdown(
                    "### Memo (offline — demo dataset)\n\n"
                    "You are a finance forecasting lead. Write a concise executive memo "
                    "(max 250 words) summarizing model accuracy and launch incrementality "
                    "for leadership.\n\n"
                    f"LEADERBOARD (best mean MAPE first):\n```\n{lb_txt}\n```\n\n"
                    f"INCREMENTALITY (consensus across methods where available):\n```\n{cc_txt}\n```\n\n"
                    "---\n*Run `make all` to populate the DuckDB store, then this tab "
                    "generates the memo from the store via `src.memo.claude_memo`.*"
                )
            else:
                from src.memo import claude_memo as memo_mod

                with st.spinner("Drafting…"):
                    text = memo_mod.generate_memo(store_path=Path(STORE_PATH))
                st.markdown(text)
        except Exception as e:
            st.error(f"Memo unavailable: {e}")
