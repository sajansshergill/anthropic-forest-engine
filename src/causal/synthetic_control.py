# src/causal/synthetic_control.py
"""
Synthetic Control incrementality estimator.
Constructs a weighted combination of donor cohorts that best matches
the treatment cohort's pre-period trajectory, then uses that synthetic
control as the post-period counterfactual.
Most robust when few control units exist — exactly the case here.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from dataclasses import dataclass
from scipy.optimize import minimize
import warnings
warnings.filterwarnings("ignore")

# ── CONFIG ──────────────────────────────────────────────────────────────────

DATE_COL    = "date"
DATA_PATH   = Path("data/raw/revenue_timeseries.parquet")
MODEL_NAME  = "synthetic_control"
PRE_DAYS    = 90
POST_DAYS   = 60

LAUNCH_EVENTS = [
    {"name": "claude_2_release",       "date": "2023-03-15"},
    {"name": "api_price_reduction",    "date": "2023-09-01"},
    {"name": "enterprise_tier_launch", "date": "2024-04-10"},
]

# Treatment: early adopters (most launch-sensitive)
TREATMENT_COL = "cohort_a_revenue"

# Donor pool: other cohorts used to build synthetic control
DONOR_COLS = ["cohort_b_revenue", "cohort_c_revenue"]


# ── OUTPUT SCHEMA ────────────────────────────────────────────────────────────

@dataclass
class SyntheticControlResult:
    event_name:      str
    event_date:      str
    lift_abs:        float
    lift_pct:        float
    ci_lower:        float
    ci_upper:        float
    cumulative_lift: float
    donor_weights:   dict      # {donor_col: weight}
    pre_fit_rmse:    float     # synthetic control fit quality in pre-period
    p_value:         float     # placebo-based two-sided p-value
    significant:     bool
    post_days:       int
    method:          str = "synthetic_control"

    def summary(self) -> str:
        sig     = "✓ significant" if self.significant else "✗ not significant"
        weights = "  ".join([f"{k}: {v:.3f}" for k, v in self.donor_weights.items()])
        return (
            f"[SynCtrl] {self.event_name} ({self.event_date})\n"
            f"  Lift      : {self.lift_pct*100:+.2f}%  "
            f"95% CI [{self.ci_lower*100:+.2f}%, {self.ci_upper*100:+.2f}%]\n"
            f"  Cum lift  : ${self.cumulative_lift:,.0f} over {self.post_days} days\n"
            f"  Pre RMSE  : ${self.pre_fit_rmse:,.0f}  {sig}\n"
            f"  Weights   : {weights}"
        )


# ── WEIGHT OPTIMIZER ─────────────────────────────────────────────────────────

def find_donor_weights(
    y_treatment: np.ndarray,
    y_donors: np.ndarray,   # shape (n_pre_days, n_donors)
) -> np.ndarray:
    """
    Find convex combination weights w such that:
      sum(w) = 1, w_i >= 0
      y_donors @ w ≈ y_treatment  (pre-period fit minimized)
    """
    n_donors = y_donors.shape[1]

    def objective(w):
        synthetic = y_donors @ w
        return np.mean((y_treatment - synthetic) ** 2)

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]
    bounds      = [(0.0, 1.0)] * n_donors
    w0          = np.ones(n_donors) / n_donors

    result = minimize(
        objective,
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-10, "maxiter": 1000}
    )

    return result.x if result.success else w0


# ── PLACEBO TEST ─────────────────────────────────────────────────────────────

def placebo_test(
    pre_donors: np.ndarray,
    post_donors: np.ndarray,
    observed_lift_pct: float,
) -> float:
    """
    Donor placebo test (leave-one-out).
    Treat each donor as if it were the treated unit, build a synthetic control
    from the remaining donors, and compute a post-period lift distribution.

    Returns a two-sided p-value: fraction of donor placebos with
    |lift| >= |observed_lift_pct| (with add-one smoothing).
    """
    _, n_donors = pre_donors.shape
    if n_donors < 2:
        return 1.0

    placebo_lifts: list[float] = []
    for j in range(n_donors):
        others = [k for k in range(n_donors) if k != j]
        if len(others) < 1:
            continue

        placebo_pre = pre_donors[:, j]
        placebo_post = post_donors[:, j]
        sc_pre = pre_donors[:, others]
        sc_post = post_donors[:, others]

        weights = find_donor_weights(placebo_pre, sc_pre)
        synthetic_post = sc_post @ weights
        baseline = float(np.mean(placebo_pre))
        lift = float(np.mean(placebo_post - synthetic_post)) / (baseline + 1e-9)
        placebo_lifts.append(lift)

    if len(placebo_lifts) == 0:
        return 1.0

    placebo_arr = np.asarray(placebo_lifts, dtype=float)
    exceed = np.sum(np.abs(placebo_arr) >= np.abs(observed_lift_pct))
    p_value = (exceed + 1.0) / (len(placebo_arr) + 1.0)
    return float(p_value)


# ── CORE ─────────────────────────────────────────────────────────────────────

def run_synthetic_control(
    df: pd.DataFrame,
    event: dict,
    pre_days: int = PRE_DAYS,
    post_days: int = POST_DAYS,
) -> SyntheticControlResult:

    df           = df.copy()
    df[DATE_COL] = pd.to_datetime(df[DATE_COL])
    df           = df.sort_values(DATE_COL).reset_index(drop=True)

    event_date = pd.Timestamp(event["date"])
    pre_start  = event_date - pd.Timedelta(days=pre_days)
    post_end   = event_date + pd.Timedelta(days=post_days - 1)

    pre_mask  = (df[DATE_COL] >= pre_start)  & (df[DATE_COL] < event_date)
    post_mask = (df[DATE_COL] >= event_date) & (df[DATE_COL] <= post_end)

    pre_df  = df[pre_mask].reset_index(drop=True)
    post_df = df[post_mask].reset_index(drop=True)

    if len(pre_df) < 10 or len(post_df) < 5:
        raise ValueError(f"Insufficient data around {event['date']}.")

    y_pre_treat  = pre_df[TREATMENT_COL].values
    y_post_treat = post_df[TREATMENT_COL].values
    y_pre_donors  = pre_df[DONOR_COLS].values
    y_post_donors = post_df[DONOR_COLS].values

    # Find optimal donor weights on pre-period
    weights = find_donor_weights(y_pre_treat, y_pre_donors)

    # Build synthetic control
    synthetic_pre  = y_pre_donors  @ weights
    synthetic_post = y_post_donors @ weights

    # Pre-period fit quality
    pre_rmse = float(np.sqrt(np.mean((y_pre_treat - synthetic_pre) ** 2)))

    # Lift calculation
    baseline     = float(np.mean(y_pre_treat))
    avg_lift_abs = float(np.mean(y_post_treat - synthetic_post))
    cum_lift     = float(np.sum(y_post_treat  - synthetic_post))
    lift_pct     = avg_lift_abs / (baseline + 1e-9)

    # Bootstrap CI on lift_pct
    boot_lifts = []
    rng        = np.random.default_rng(42)
    for _ in range(500):
        idx       = rng.integers(0, len(y_post_treat), len(y_post_treat))
        boot_lift = float(np.mean(
            y_post_treat[idx] - synthetic_post[idx]
        )) / (baseline + 1e-9)
        boot_lifts.append(boot_lift)
    ci_lower = float(np.percentile(boot_lifts, 2.5))
    ci_upper = float(np.percentile(boot_lifts, 97.5))

    # Placebo significance test
    p_value = placebo_test(
        y_pre_donors,
        y_post_donors,
        observed_lift_pct=lift_pct,
    )

    donor_weights = {col: float(w) for col, w in zip(DONOR_COLS, weights)}

    return SyntheticControlResult(
        event_name      = event["name"],
        event_date      = event["date"],
        lift_abs        = avg_lift_abs,
        lift_pct        = lift_pct,
        ci_lower        = ci_lower,
        ci_upper        = ci_upper,
        cumulative_lift = cum_lift,
        donor_weights   = donor_weights,
        pre_fit_rmse    = pre_rmse,
        p_value         = p_value,
        significant     = p_value < 0.05,
        post_days       = len(post_df),
    )


def run_all(
    df: pd.DataFrame,
    events: list[dict] = LAUNCH_EVENTS,
) -> tuple[list[SyntheticControlResult], pd.DataFrame]:

    results = []
    for event in events:
        try:
            r = run_synthetic_control(df, event)
            results.append(r)
            print(r.summary())
        except Exception as e:
            print(f"[SynCtrl] {event['name']} FAILED: {e}")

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
            "pre_fit_rmse":    r.pre_fit_rmse,
            "significant":     r.significant,
        }
        for r in results
    ]
    return results, pd.DataFrame(records)


# ── STANDALONE RUN ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    df = pd.read_parquet(DATA_PATH)
    print(f"\n{'='*55}")
    print("  Synthetic Control — Launch Incrementality")
    print(f"{'='*55}\n")
    results, df_out = run_all(df)
    print(f"\nResults DataFrame:\n{df_out.to_string(index=False)}")