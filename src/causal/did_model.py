# src/causal/did_model.py
"""
Difference-in-Differences (DiD) incrementality estimator.
For each launch event, compares revenue trajectory of a
treatment cohort vs a control cohort before and after the event.
Treatment: cohort_a (early adopters — first movers on launches)
Control:   cohort_c (enterprise — slow ramp, less launch-sensitive)
"""

import pandas as pd
import statsmodels.formula.api as smf
from pathlib import Path
from dataclasses import dataclass
import warnings
warnings.filterwarnings("ignore")

# ── CONFIG ──────────────────────────────────────────────────────────────────

DATE_COL      = "date"
DATA_PATH     = Path("data/raw/revenue_timeseries.parquet")
WINDOW_DAYS   = 60      # days before and after launch to include in DiD window
MODEL_NAME    = "did"

LAUNCH_EVENTS = [
    {"name": "claude_2_release",       "date": "2023-03-15"},
    {"name": "api_price_reduction",    "date": "2023-09-01"},
    {"name": "enterprise_tier_launch", "date": "2024-04-10"},
]

# Treatment = cohort most responsive to launches
# Control   = cohort least responsive (used as counterfactual)
TREATMENT_COL = "cohort_a_revenue"
CONTROL_COL   = "cohort_c_revenue"


# ── OUTPUT SCHEMA ────────────────────────────────────────────────────────────

@dataclass
class DIDResult:
    event_name:      str
    event_date:      str
    lift_pct:        float     # estimated % revenue lift from the launch
    lift_abs:        float     # absolute revenue lift ($/day avg post-launch)
    ci_lower:        float     # 95% CI lower bound on lift_pct
    ci_upper:        float     # 95% CI upper bound on lift_pct
    cumulative_lift: float     # approximate total $ lift over post window
    p_value:         float     # p-value on DiD interaction term
    significant:     bool      # p < 0.05
    pre_window_days: int
    post_window_days: int
    method:          str = "did"

    def summary(self) -> str:
        sig = "✓ significant" if self.significant else "✗ not significant"
        return (
            f"[DiD] {self.event_name} ({self.event_date})\n"
            f"  Lift     : {self.lift_pct*100:+.2f}%  "
            f"95% CI [{self.ci_lower*100:+.2f}%, {self.ci_upper*100:+.2f}%]\n"
            f"  Abs lift : ${self.lift_abs:,.0f}/day avg\n"
            f"  p-value  : {self.p_value:.4f}  {sig}\n"
            f"  Window   : {self.pre_window_days}d pre / {self.post_window_days}d post"
        )


# ── CORE ─────────────────────────────────────────────────────────────────────

def run_did(
    df: pd.DataFrame,
    event: dict,
    window_days: int = WINDOW_DAYS
) -> DIDResult:
    """
    Standard 2×2 DiD estimator in regression form:

      revenue = β0 + β1·post + β2·treated + β3·(post × treated) + ε

    β3 is the DiD estimator — the causal lift attributable to the launch
    on the treatment cohort relative to the control cohort.
    """
    df        = df.copy()
    df[DATE_COL] = pd.to_datetime(df[DATE_COL])
    event_date   = pd.Timestamp(event["date"])

    # Slice window
    pre  = df[(df[DATE_COL] >= event_date - pd.Timedelta(days=window_days)) &
              (df[DATE_COL] <  event_date)].copy()
    post = df[(df[DATE_COL] >= event_date) &
              (df[DATE_COL] <  event_date + pd.Timedelta(days=window_days))].copy()

    if len(pre) == 0 or len(post) == 0:
        raise ValueError(f"Insufficient data around {event['date']} for DiD window.")

    # Build panel: stack treatment + control for pre and post
    def make_panel(period_df: pd.DataFrame, is_post: int) -> pd.DataFrame:
        treated = pd.DataFrame({
            "revenue": period_df[TREATMENT_COL].values,
            "post":    is_post,
            "treated": 1,
            "date":    period_df[DATE_COL].values,
        })
        control = pd.DataFrame({
            "revenue": period_df[CONTROL_COL].values,
            "post":    is_post,
            "treated": 0,
            "date":    period_df[DATE_COL].values,
        })
        return pd.concat([treated, control], ignore_index=True)

    panel = pd.concat([
        make_panel(pre,  is_post=0),
        make_panel(post, is_post=1),
    ], ignore_index=True)

    # OLS regression with interaction term
    result = smf.ols(
        "revenue ~ post + treated + post:treated",
        data=panel
    ).fit(cov_type="HC3")   # heteroskedasticity-robust SEs

    # Extract DiD coefficient (β3 = post:treated interaction)
    did_coef  = result.params["post:treated"]
    did_se    = result.bse["post:treated"]
    did_pval  = result.pvalues["post:treated"]
    ci        = result.conf_int(alpha=0.05).loc["post:treated"]

    # Baseline: mean treatment revenue in pre-period
    baseline  = panel[(panel["post"] == 0) & (panel["treated"] == 1)]["revenue"].mean()
    lift_pct  = did_coef / (baseline + 1e-9)
    ci_lower  = ci[0] / (baseline + 1e-9)
    ci_upper  = ci[1] / (baseline + 1e-9)
    post_n    = len(post)
    cumulative_lift = did_coef * float(post_n)

    return DIDResult(
        event_name       = event["name"],
        event_date       = event["date"],
        lift_pct         = lift_pct,
        lift_abs         = did_coef,
        ci_lower         = ci_lower,
        ci_upper         = ci_upper,
        cumulative_lift  = cumulative_lift,
        p_value          = did_pval,
        significant      = did_pval < 0.05,
        pre_window_days  = len(pre),
        post_window_days = post_n,
    )


def run_all(
    df: pd.DataFrame,
    events: list[dict] = LAUNCH_EVENTS,
    window_days: int = WINDOW_DAYS
) -> tuple[list[DIDResult], pd.DataFrame]:

    results = []
    for event in events:
        try:
            r = run_did(df, event, window_days)
            results.append(r)
            print(r.summary())
        except Exception as e:
            print(f"[DiD] {event['name']} FAILED: {e}")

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
    print("  DiD — Launch Incrementality Estimation")
    print(f"{'='*55}\n")
    results, df_out = run_all(df)
    print(f"\nResults DataFrame:\n{df_out.to_string(index=False)}")