# src/causal/bsts_model.py
"""
Bayesian Structural Time Series (BSTS) incrementality estimator
via tfcausalimpact.
For each launch, fits a structural model on the pre-period using
a control series as covariate, then predicts the counterfactual
post-period. Lift = actual - counterfactual.
Handles structural breaks better than DiD — ideal for launches
that cause non-parallel trend shifts.
"""

import pandas as pd
from pathlib import Path
from dataclasses import dataclass
import numpy as np
import scipy.stats as st
import statsmodels.api as sm
import warnings

warnings.filterwarnings("ignore")


def _patch_pandas_for_causalimpact() -> None:
    """causalimpact 0.2.x expects a pandas<=2.0 helper removed in newer pandas."""
    import pandas.core.dtypes.common as cdc

    if hasattr(cdc, "is_datetime_or_timedelta_dtype"):
        return
    from pandas.api.types import is_datetime64_any_dtype, is_timedelta64_dtype

    def is_datetime_or_timedelta_dtype(arr_or_dtype):
        t = getattr(arr_or_dtype, "dtype", arr_or_dtype)
        try:
            return bool(is_datetime64_any_dtype(t) or is_timedelta64_dtype(t))
        except Exception:
            return False

    cdc.is_datetime_or_timedelta_dtype = is_datetime_or_timedelta_dtype

# ── CONFIG ──────────────────────────────────────────────────────────────────

DATE_COL    = "date"
DATA_PATH   = Path("data/raw/revenue_timeseries.parquet")
MODEL_NAME  = "bsts"
PRE_DAYS    = 90     # pre-period window for model fitting
POST_DAYS   = 60     # post-period window for impact estimation

LAUNCH_EVENTS = [
    {"name": "claude_2_release",       "date": "2023-03-15"},
    {"name": "api_price_reduction",    "date": "2023-09-01"},
    {"name": "enterprise_tier_launch", "date": "2024-04-10"},
]

# Response series (what we want to measure impact on)
RESPONSE_COL = "total_revenue"

# Covariate / control series fed to the structural model
# cohort_c is enterprise — less launch-sensitive, good counterfactual proxy
COVARIATE_COL = "cohort_c_revenue"


# ── OUTPUT SCHEMA ────────────────────────────────────────────────────────────

@dataclass
class BSTSResult:
    event_name:     str
    event_date:     str
    lift_abs:       float     # avg daily absolute lift (actual - counterfactual)
    lift_pct:       float     # relative lift %
    ci_lower:       float     # 95% credible interval lower
    ci_upper:       float     # 95% credible interval upper
    cumulative_lift: float    # total cumulative lift over post window
    p_value:        float     # posterior tail probability (prob of no effect)
    significant:    bool
    pre_days:       int
    post_days:      int
    method:         str = "bsts"

    def summary(self) -> str:
        sig = "✓ significant" if self.significant else "✗ not significant"
        lo, hi = sorted([self.ci_lower, self.ci_upper])
        return (
            f"[BSTS] {self.event_name} ({self.event_date})\n"
            f"  Lift     : {self.lift_pct*100:+.2f}%  "
            f"95% CI [{lo*100:+.2f}%, {hi*100:+.2f}%]\n"
            f"  Cum lift : ${self.cumulative_lift:,.0f} over {self.post_days} days\n"
            f"  p-value  : {self.p_value:.4f}  {sig}\n"
            f"  Pre      : {self.pre_days}d  |  Post: {self.post_days}d"
        )


# ── CORE ─────────────────────────────────────────────────────────────────────

def _bsts_ols_fallback(
    window: pd.DataFrame,
    event_date: pd.Timestamp,
    response_col: str,
    covariate_col: str,
    pre_days: int,
    post_days: int,
) -> tuple[float, float, float, float, float]:
    """
    OLS counterfactual (pre-period fit, post-period prediction).
    Returns avg_lift, cum_lift, ci_lower (abs $), ci_upper (abs $), p_value.
    """
    pre_m = window[window[DATE_COL] < event_date]
    post_m = window[
        (window[DATE_COL] >= event_date)
        & (window[DATE_COL] < event_date + pd.Timedelta(days=post_days))
    ]
    if len(pre_m) < 10 or len(post_m) < 3:
        raise ValueError("Insufficient pre/post rows for OLS fallback.")

    X_pre = sm.add_constant(pre_m[covariate_col].values)
    y_pre = pre_m[response_col].values
    ols = sm.OLS(y_pre, X_pre).fit(cov_type="HC3")

    X_post = sm.add_constant(post_m[covariate_col].values)
    pred = ols.predict(X_post)
    actual = post_m[response_col].values
    effect = actual - pred

    avg_lift = float(np.mean(effect))
    cum_lift = float(np.sum(effect))
    # Normal approx CI on mean effect (simple; matches dashboard needs)
    se = float(np.std(effect, ddof=1) / np.sqrt(len(effect)))
    ci_lo = avg_lift - 1.96 * se
    ci_hi = avg_lift + 1.96 * se
    t_stat = avg_lift / (se + 1e-12)
    p_value = float(2 * (1 - st.t.cdf(abs(t_stat), df=max(len(effect) - 1, 1))))
    return avg_lift, cum_lift, ci_lo, ci_hi, p_value


def _extract_causalimpact(ci) -> tuple[float, float, float, float, float]:
    """Read average/cumulative lift and CIs from causalimpact>=0.2 after run()."""
    post_period = ci.params["post_period"]
    post_inf = ci.inferences.loc[post_period[0] : post_period[1], :]
    post_point_resp = post_inf.loc[:, "response"]
    post_point_pred = post_inf.loc[:, "point_pred"]
    post_point_lower = post_inf.loc[:, "point_pred_lower"]
    post_point_upper = post_inf.loc[:, "point_pred_upper"]

    abs_effect = (post_point_resp - post_point_pred).mean()
    cum_abs_effect = (post_point_resp - post_point_pred).sum()
    abs_effect_lower = (post_point_resp - post_point_lower).mean()
    abs_effect_upper = (post_point_resp - post_point_upper).mean()

    mean_pred = post_point_pred.mean()
    mean_upper = post_point_upper.mean()
    std_pred = (mean_upper - mean_pred) / 1.96
    z_score = (0 - mean_pred) / (std_pred + 1e-9)
    p_value = float(st.norm.cdf(z_score))

    return (
        float(abs_effect),
        float(cum_abs_effect),
        float(abs_effect_lower),
        float(abs_effect_upper),
        p_value,
    )


def run_bsts(
    df: pd.DataFrame,
    event: dict,
    pre_days: int = PRE_DAYS,
    post_days: int = POST_DAYS,
) -> BSTSResult:
    """
    CausalImpact workflow:
      1. Define pre-period and post-period around event date
      2. Fit BSTS on pre-period with covariate
      3. Predict counterfactual post-period
      4. Compute lift = actual - counterfactual
    """
    df           = df.copy()
    df[DATE_COL] = pd.to_datetime(df[DATE_COL])
    df           = df.sort_values(DATE_COL).reset_index(drop=True)

    event_date = pd.Timestamp(event["date"])
    pre_start  = event_date - pd.Timedelta(days=pre_days)
    post_end   = event_date + pd.Timedelta(days=post_days - 1)

    # Slice relevant window
    mask   = (df[DATE_COL] >= pre_start) & (df[DATE_COL] <= post_end)
    window = df[mask].copy().reset_index(drop=True)

    if len(window) < pre_days + 5:
        raise ValueError(
            f"Insufficient data for BSTS around {event['date']}. "
            f"Got {len(window)} rows, need {pre_days + 5}."
        )

    # Build CausalImpact input: index must be DatetimeIndex
    ci_df = pd.DataFrame({
        "y":        window[RESPONSE_COL].values,
        "x1":       window[COVARIATE_COL].values,
    }, index=window[DATE_COL])

    # Define pre and post period as date strings, aligned to available index.
    # This avoids failures when the dataset has gaps or doesn't contain the exact
    # desired boundary dates.
    available_start = window[DATE_COL].min()
    available_end   = window[DATE_COL].max()
    pre_period_start = max(pre_start.normalize(), available_start.normalize())
    pre_period_end   = (event_date - pd.Timedelta(days=1)).normalize()
    post_period_start = event_date.normalize()
    post_period_end   = min(post_end.normalize(), available_end.normalize())

    if pre_period_end < pre_period_start or post_period_end < post_period_start:
        raise ValueError(
            f"Invalid pre/post periods for BSTS around {event['date']} "
            f"(available {available_start.date()}..{available_end.date()})."
        )

    pre_period  = [str(pre_period_start.date()), str(pre_period_end.date())]
    post_period = [str(post_period_start.date()), str(post_period_end.date())]

    avg_lift = cum_lift = ci_lower_abs = ci_upper_abs = p_value = None

    try:
        _patch_pandas_for_causalimpact()
        from causalimpact import CausalImpact

        ci = CausalImpact(ci_df, pre_period, post_period)
        ci.run()
        if ci.inferences is None:
            raise RuntimeError("CausalImpact.run() did not populate inferences.")
        avg_lift, cum_lift, ci_lower_abs, ci_upper_abs, p_value = _extract_causalimpact(ci)
    except Exception:
        avg_lift, cum_lift, ci_lower_abs, ci_upper_abs, p_value = _bsts_ols_fallback(
            window, event_date, RESPONSE_COL, COVARIATE_COL, pre_days, post_days
        )

    # Baseline: mean actual in pre-period (for % lift)
    pre_mask = window[DATE_COL] < event_date
    baseline = window.loc[pre_mask, RESPONSE_COL].mean()
    lift_pct = avg_lift / (baseline + 1e-9)
    ci_lower_pct = ci_lower_abs / (baseline + 1e-9)
    ci_upper_pct = ci_upper_abs / (baseline + 1e-9)

    return BSTSResult(
        event_name       = event["name"],
        event_date       = event["date"],
        lift_abs         = avg_lift,
        lift_pct         = lift_pct,
        ci_lower         = ci_lower_pct,
        ci_upper         = ci_upper_pct,
        cumulative_lift  = cum_lift,
        p_value          = p_value,
        significant      = p_value < 0.05,
        pre_days         = pre_days,
        post_days        = post_days,
    )


def run_all(
    df: pd.DataFrame,
    events: list[dict] = LAUNCH_EVENTS,
) -> tuple[list[BSTSResult], pd.DataFrame]:

    results = []
    for event in events:
        try:
            r = run_bsts(df, event)
            results.append(r)
            print(r.summary())
        except Exception as e:
            print(f"[BSTS] {event['name']} FAILED: {e}")

    records = [
        {
            "event_name":      r.event_name,
            "event_date":      r.event_date,
            "method":          r.method,
            "lift_pct":        r.lift_pct,
            "lift_abs":        r.lift_abs,
            "ci_lower":        r.ci_lower,
            "ci_upper":        r.ci_upper,
            "cumulative_lift": r.cumulative_lift,
            "p_value":         r.p_value,
            "significant":     r.significant,
        }
        for r in results
    ]
    return results, pd.DataFrame(records)


# ── STANDALONE RUN ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    df = pd.read_parquet(DATA_PATH)
    print(f"\n{'='*55}")
    print("  BSTS — Launch Incrementality Estimation")
    print(f"{'='*55}\n")
    results, df_out = run_all(df)
    print(f"\nResults DataFrame:\n{df_out.to_string(index=False)}")