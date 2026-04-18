# src/forecasting/lgbm_model.py
"""
LightGBM revenue forecaster.
Features: lag values, rolling stats, calendar covariates, launch event flags.
Outputs predictions to DuckDB forecast store schema.
"""

import numpy as np
import pandas as pd
import lightgbm as lgb
import mlflow
import mlflow.lightgbm
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_percentage_error
import warnings
warnings.filterwarnings("ignore")

# ── CONFIG ──────────────────────────────────────────────────────────────────

TARGET_COL   = "total_revenue"
DATE_COL     = "date"
LAUNCH_COLS  = [
    "launch_claude_2_release",
    "launch_api_price_reduction",
    "launch_enterprise_tier_launch"
]

LGBM_PARAMS = {
    "objective":        "regression",
    "metric":           "mape",
    "learning_rate":    0.05,
    "num_leaves":       64,
    "min_child_samples": 20,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq":     5,
    "reg_alpha":        0.1,
    "reg_lambda":       0.1,
    "n_estimators":     500,
    "early_stopping_rounds": 40,
    "verbose":          -1,
}

LAG_DAYS      = [1, 2, 3, 7, 14, 21, 28]
ROLLING_WINS  = [7, 14, 28]
DATA_PATH     = Path("data/raw/revenue_timeseries.parquet")
MODEL_NAME    = "lgbm"


# ── FEATURE ENGINEERING ─────────────────────────────────────────────────────

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df[DATE_COL] = pd.to_datetime(df[DATE_COL])
    df = df.sort_values(DATE_COL).reset_index(drop=True)

    # Calendar features
    df["dayofweek"]   = df[DATE_COL].dt.dayofweek
    df["dayofmonth"]  = df[DATE_COL].dt.day
    df["dayofyear"]   = df[DATE_COL].dt.dayofyear
    df["weekofyear"]  = df[DATE_COL].dt.isocalendar().week.astype(int)
    df["month"]       = df[DATE_COL].dt.month
    df["quarter"]     = df[DATE_COL].dt.quarter
    df["year"]        = df[DATE_COL].dt.year
    df["is_weekend"]  = (df["dayofweek"] >= 5).astype(int)
    df["is_month_end"]= df[DATE_COL].dt.is_month_end.astype(int)
    df["is_quarter_end"] = df[DATE_COL].dt.is_quarter_end.astype(int)

    # Fourier terms for annual seasonality (k=2)
    for k in [1, 2]:
        df[f"sin_annual_{k}"] = np.sin(2 * np.pi * k * df["dayofyear"] / 365.25)
        df[f"cos_annual_{k}"] = np.cos(2 * np.pi * k * df["dayofyear"] / 365.25)

    # Lag features
    for lag in LAG_DAYS:
        df[f"lag_{lag}"] = df[TARGET_COL].shift(lag)

    # Rolling stats
    for win in ROLLING_WINS:
        df[f"roll_mean_{win}"] = df[TARGET_COL].shift(1).rolling(win).mean()
        df[f"roll_std_{win}"]  = df[TARGET_COL].shift(1).rolling(win).std()
        df[f"roll_max_{win}"]  = df[TARGET_COL].shift(1).rolling(win).max()
        df[f"roll_min_{win}"]  = df[TARGET_COL].shift(1).rolling(win).min()

    # Revenue momentum
    df["mom_7_28"]  = df["roll_mean_7"]  / (df["roll_mean_28"]  + 1e-9)
    df["mom_7_14"]  = df["roll_mean_7"]  / (df["roll_mean_14"]  + 1e-9)

    # Launch event flags (from simulation)
    for col in LAUNCH_COLS:
        if col in df.columns:
            df[col] = df[col].astype(int)

    # Drop rows with NaN from lag/rolling (max lag = 28)
    df = df.dropna().reset_index(drop=True)

    return df


def get_feature_cols(df: pd.DataFrame) -> list[str]:
    exclude = {DATE_COL, TARGET_COL, "cohort_a", "cohort_b", "cohort_c",
               "cohort_a_revenue", "cohort_b_revenue", "cohort_c_revenue",
               "total_usage_M"}
    return [c for c in df.columns if c not in exclude]


# ── TRAINING ────────────────────────────────────────────────────────────────

class LGBMForecaster:

    def __init__(self, params: dict = LGBM_PARAMS):
        self.params   = params
        self.model    = None
        self.features = None
        self.scaler   = StandardScaler()

    def fit(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        log_mlflow: bool = True
    ) -> "LGBMForecaster":

        train_feat = build_features(train_df)
        val_feat   = build_features(val_df)

        self.features = get_feature_cols(train_feat)

        X_train = train_feat[self.features]
        y_train = train_feat[TARGET_COL]
        X_val   = val_feat[self.features]
        y_val   = val_feat[TARGET_COL]

        if log_mlflow:
            mlflow.set_experiment("anthropic_forecast")
            mlflow.start_run(run_name=f"{MODEL_NAME}_train")
            mlflow.log_params(self.params)

        self.model = lgb.LGBMRegressor(**self.params)
        self.model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(self.params["early_stopping_rounds"], verbose=False),
                       lgb.log_evaluation(period=-1)]
        )

        val_preds = self.model.predict(X_val)
        val_mape  = mean_absolute_percentage_error(y_val, val_preds)

        print(f"  [LGBM] Val MAPE: {val_mape:.4f} ({val_mape*100:.2f}%)")

        if log_mlflow:
            mlflow.log_metric("val_mape", val_mape)
            mlflow.lightgbm.log_model(self.model, artifact_path="lgbm_model")
            mlflow.end_run()

        return self

    def predict(self, df: pd.DataFrame, train_context: pd.DataFrame | None = None) -> pd.DataFrame:
        """
        If `train_context` is provided, lags/rolls are computed on [context || df]
        so evaluation rows match `len(df)` (required for rolling backtests).
        """
        if train_context is not None:
            combined = (
                pd.concat([train_context, df], ignore_index=True)
                .sort_values(DATE_COL)
                .reset_index(drop=True)
            )
        else:
            combined = df.sort_values(DATE_COL).reset_index(drop=True)

        feat_df = build_features(combined)
        want = df[[DATE_COL, TARGET_COL]].copy()
        sub = want.merge(feat_df, on=DATE_COL, how="inner", suffixes=("", "_feat"))
        if sub.empty:
            raise ValueError("LGBM predict: no overlapping dates after feature build — check history.")

        X     = sub[self.features]
        preds = self.model.predict(X)

        return pd.DataFrame({
            "date":     sub[DATE_COL].values,
            "y_pred":   preds,
            "y_actual": sub[TARGET_COL].values,
            "model":    MODEL_NAME,
        })

    def feature_importance(self) -> pd.DataFrame:
        imp = pd.DataFrame({
            "feature":    self.features,
            "importance": self.model.feature_importances_
        }).sort_values("importance", ascending=False)
        return imp


# ── STANDALONE RUN ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    df = pd.read_parquet(DATA_PATH)
    df[DATE_COL] = pd.to_datetime(df[DATE_COL])

    # Simple 80/10/10 split for smoke test
    n       = len(df)
    train   = df.iloc[:int(n * 0.80)]
    val     = df.iloc[int(n * 0.80):int(n * 0.90)]
    test    = df.iloc[int(n * 0.90):]

    print("\n[LGBM] Fitting model...")
    model = LGBMForecaster()
    model.fit(train, val, log_mlflow=False)

    print("\n[LGBM] Predicting on test set...")
    preds = model.predict(test, train_context=train)
    mape  = mean_absolute_percentage_error(preds["y_actual"], preds["y_pred"])
    print(f"  Test MAPE : {mape*100:.2f}%")
    print(f"  Predictions sample:\n{preds.head()}")

    print("\n[LGBM] Top 10 features:")
    print(model.feature_importance().head(10).to_string(index=False))