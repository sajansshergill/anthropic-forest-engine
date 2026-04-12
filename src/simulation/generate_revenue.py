# src/simulation/generate_revenue.py
"""
Synthetic API revenue time series generator.
Simulates Anthropic-style consumption-based revenue:
  daily token usage × price tier → daily revenue
  with trend, seasonality, noise, and 3 injected launch events.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import json

# ── CONFIG ──────────────────────────────────────────────────────────────────

SEED = 42
START_DATE = "2022-01-01"
END_DATE   = "2024-12-31"

# Three simulated product launches — each causes a structural step-change
LAUNCH_EVENTS = [
    {
        "name": "claude_2_release",
        "date": "2023-03-15",
        "description": "Major model release — step-up in adoption",
        "revenue_lift_pct": 0.35,   # +35% permanent step-change
        "ramp_days": 14,            # gradual ramp over 14 days
        "spike_day_multiplier": 1.8 # launch-day spike
    },
    {
        "name": "api_price_reduction",
        "date": "2023-09-01",
        "description": "Input token price cut — volume surge",
        "revenue_lift_pct": 0.20,
        "ramp_days": 21,
        "spike_day_multiplier": 1.3
    },
    {
        "name": "enterprise_tier_launch",
        "date": "2024-04-10",
        "description": "New enterprise tier — higher ARPU segment",
        "revenue_lift_pct": 0.28,
        "ramp_days": 30,
        "spike_day_multiplier": 1.5
    }
]

# Price tiers ($/1M tokens) — shift over time as pricing evolves
PRICE_TIERS = {
    "input":  {"2022": 11.02, "2023": 8.00,  "2024": 6.00},
    "output": {"2022": 32.68, "2023": 24.00, "2024": 18.00},
}

OUTPUT_DIR = Path("data/raw")


# ── HELPERS ─────────────────────────────────────────────────────────────────

def get_price(date: pd.Timestamp, tier: str) -> float:
    year = str(date.year)
    return PRICE_TIERS[tier].get(year, PRICE_TIERS[tier]["2024"])


def build_base_usage(dates: pd.DatetimeIndex, rng: np.random.Generator) -> np.ndarray:
    """
    Base daily token usage (millions) before launch effects.
    Components:
      - Exponential growth trend
      - Weekly seasonality (weekday peak, weekend trough)
      - Annual seasonality (Q4 enterprise budget flush)
      - Multiplicative noise
    """
    n = len(dates)
    t = np.arange(n)

    # Exponential growth: starts at ~500M tokens/day, doubles ~every 18 months
    growth_rate = np.log(2) / 540
    trend = 500 * np.exp(growth_rate * t)

    # Weekly seasonality — Mon-Fri higher, Sat-Sun ~40% lower
    dow = dates.dayofweek  # 0=Mon, 6=Sun
    weekly = np.where(dow < 5, 1.0, 0.60)

    # Annual seasonality — Q4 budget flush (+15%), Jan dip (-10%)
    month = dates.month
    annual = np.ones(n)
    annual[month == 1]  = 0.90   # January dip
    annual[month == 11] = 1.10   # November ramp
    annual[month == 12] = 1.15   # December flush

    # Multiplicative noise (realistic day-to-day variance)
    noise = rng.lognormal(mean=0.0, sigma=0.06, size=n)

    return trend * weekly * annual * noise


def apply_launch_effects(
    base: np.ndarray,
    dates: pd.DatetimeIndex,
    events: list[dict]
) -> tuple[np.ndarray, pd.DataFrame]:
    """
    Inject each launch event as:
      - A launch-day spike (multiplicative)
      - A gradual ramp to a permanent step-change level
    Returns modified usage array + event log DataFrame.
    """
    usage = base.copy()
    date_index = {d: i for i, d in enumerate(dates)}
    event_log = []

    for ev in events:
        launch_date = pd.Timestamp(ev["date"])
        if launch_date not in date_index:
            print(f"  [WARN] Launch date {ev['date']} not in date range — skipping.")
            continue

        idx = date_index[launch_date]
        lift = ev["revenue_lift_pct"]
        ramp = ev["ramp_days"]
        spike = ev["spike_day_multiplier"]

        # Launch-day spike
        usage[idx] *= spike

        # Ramp: linearly interpolate from 1.0 → (1 + lift) over ramp_days
        for r in range(1, ramp + 1):
            if idx + r >= len(usage):
                break
            ramp_factor = 1.0 + lift * (r / ramp)
            usage[idx + r] *= ramp_factor

        # Permanent step-change after ramp
        post_ramp_start = idx + ramp + 1
        if post_ramp_start < len(usage):
            usage[post_ramp_start:] *= (1 + lift)

        event_log.append({
            "event_name":   ev["name"],
            "event_date":   ev["date"],
            "description":  ev["description"],
            "lift_pct":     lift,
            "ramp_days":    ramp,
            "spike_mult":   spike,
            "idx":          idx
        })
        print(f"  ✓ Injected: {ev['name']} on {ev['date']} (+{lift*100:.0f}% lift, {ramp}d ramp)")

    return usage, pd.DataFrame(event_log)


def build_user_cohorts(
    dates: pd.DatetimeIndex,
    usage: np.ndarray,
    rng: np.random.Generator
) -> pd.DataFrame:
    """
    Split total usage into 3 user cohorts.
    Used later by DiD as treatment/control segments.
      - cohort_a: early adopters (40% of usage, first movers on launches)
      - cohort_b: mid-market (35% of usage, moderate launch response)
      - cohort_c: enterprise (25% of usage, slow ramp, high ARPU)
    """
    cohort_splits = {"cohort_a": 0.40, "cohort_b": 0.35, "cohort_c": 0.25}
    cohorts = {}
    for cohort, share in cohort_splits.items():
        noise = rng.lognormal(mean=0.0, sigma=0.04, size=len(dates))
        cohorts[cohort] = usage * share * noise

    return pd.DataFrame(cohorts, index=dates)


def compute_revenue(
    usage_df: pd.DataFrame,
    dates: pd.DatetimeIndex
) -> pd.DataFrame:
    """
    Convert token usage (millions) → revenue ($).
    Assumes 70/30 input/output token split.
    Revenue = usage_M * 0.70 * price_input + usage_M * 0.30 * price_output
    """
    input_prices  = np.array([get_price(d, "input")  for d in dates])
    output_prices = np.array([get_price(d, "output") for d in dates])

    for col in usage_df.columns:
        usage = usage_df[col].values
        usage_df[f"{col}_revenue"] = (
            usage * 0.70 * input_prices +
            usage * 0.30 * output_prices
        )

    return usage_df


# ── MAIN ────────────────────────────────────────────────────────────────────

def generate(seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng   = np.random.default_rng(seed)
    dates = pd.date_range(start=START_DATE, end=END_DATE, freq="D")

    print(f"\n{'='*55}")
    print(f"  AnthropicForecast — Revenue Simulation")
    print(f"  Period : {START_DATE} → {END_DATE}  ({len(dates)} days)")
    print(f"  Seed   : {seed}")
    print(f"{'='*55}\n")

    # 1. Base usage
    print("[1/4] Building base token usage...")
    base_usage = build_base_usage(dates, rng)

    # 2. Launch events
    print("[2/4] Injecting launch events...")
    usage_with_events, event_log = apply_launch_effects(base_usage, dates, LAUNCH_EVENTS)

    # 3. Cohort split
    print("[3/4] Splitting into user cohorts...")
    cohort_df = build_user_cohorts(dates, usage_with_events, rng)

    # 4. Revenue calculation
    print("[4/4] Computing revenue from token usage × price tiers...")
    cohort_df = compute_revenue(cohort_df, dates)

    # Build master time series
    cohort_df["total_usage_M"]  = cohort_df[["cohort_a", "cohort_b", "cohort_c"]].sum(axis=1)
    cohort_df["total_revenue"]  = cohort_df[["cohort_a_revenue", "cohort_b_revenue", "cohort_c_revenue"]].sum(axis=1)
    cohort_df["date"]           = dates
    cohort_df                   = cohort_df.reset_index(drop=True)

    # Mark launch event dates as binary flags (for Prophet regressors)
    for ev in LAUNCH_EVENTS:
        cohort_df[f"launch_{ev['name']}"] = (
            cohort_df["date"] >= ev["date"]
        ).astype(int)

    return cohort_df, event_log


def save(df: pd.DataFrame, event_log: pd.DataFrame) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    ts_path    = OUTPUT_DIR / "revenue_timeseries.parquet"
    event_path = OUTPUT_DIR / "launch_events.json"
    csv_path   = OUTPUT_DIR / "revenue_timeseries.csv"

    df.to_parquet(ts_path, index=False)
    df.to_csv(csv_path, index=False)
    event_log.to_json(event_path, orient="records", indent=2)

    print(f"\n{'='*55}")
    print(f"  Saved:")
    print(f"    {ts_path}  ({len(df)} rows)")
    print(f"    {csv_path}")
    print(f"    {event_path}  ({len(event_log)} events)")
    print(f"\n  Revenue range:")
    print(f"    Min : ${df['total_revenue'].min():>12,.0f}/day")
    print(f"    Max : ${df['total_revenue'].max():>12,.0f}/day")
    print(f"    Mean: ${df['total_revenue'].mean():>12,.0f}/day")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    df, event_log = generate()
    save(df, event_log)