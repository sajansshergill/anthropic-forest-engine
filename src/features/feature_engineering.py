# src/features/feature_engineering.py
"""
DuckDB feature layer: loads the canonical revenue parquet into a queryable
`revenue_daily` table for analytics and downstream SQL consumers.
Model-specific lag/rolling features stay in each forecaster (e.g. LGBM).
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

DEFAULT_PARQUET = Path("data/raw/revenue_timeseries.parquet")
DEFAULT_DB = Path("data/features/revenue_features.duckdb")


def build_feature_layer(
    parquet_path: Path = DEFAULT_PARQUET,
    duckdb_path: Path = DEFAULT_DB,
    table_name: str = "revenue_daily",
) -> None:
    if not parquet_path.exists():
        raise FileNotFoundError(f"Missing {parquet_path} — run simulation first.")

    duckdb_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(parquet_path)
    df["date"] = pd.to_datetime(df["date"]).dt.date

    con = duckdb.connect(str(duckdb_path))
    con.execute(f"DROP TABLE IF EXISTS {table_name}")
    con.register("_feat_df", df)
    con.execute(
        f"CREATE TABLE {table_name} AS SELECT * FROM _feat_df ORDER BY date"
    )
    con.unregister("_feat_df")
    n = con.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]
    con.close()

    print(f"  [Features] {duckdb_path}  →  {table_name}  ({n} rows)")


if __name__ == "__main__":
    build_feature_layer()
