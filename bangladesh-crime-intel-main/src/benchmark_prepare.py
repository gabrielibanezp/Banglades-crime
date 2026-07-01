import pandas as pd
import numpy as np

RAW_PATH = "data/raw/bangladesh_crime.csv"

def _norm_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = (df.columns
                  .str.strip()
                  .str.lower()
                  .str.replace(" ", "_")
                  .str.replace("-", "_"))
    return df

def prepare_data(path: str = RAW_PATH):
    # 1) Read & normalize
    df_raw = pd.read_csv(path)
    df = _norm_cols(df_raw)

    # 2) Map columns -> canonical (district, month, incidents, year)
    #    Your file has incident_month & incident_district, no year, no incidents
    if "incident_month" not in df.columns:
        raise ValueError("Column 'incident_month' not found in CSV.")
    if "incident_district" not in df.columns:
        raise ValueError("Column 'incident_district' not found in CSV.")

    df["month"] = pd.to_numeric(df["incident_month"], errors="coerce").astype("Int64")
    df["district"] = df["incident_district"].astype(str).str.strip().str.lower()

    # Single-year dataset -> synthesize a year (e.g., 2020)
    df["year"] = 2020

    # 3) Aggregate: incidents = count of rows per district×month
    #    (each row is an event like 'murder', etc.)
    agg = (df
           .groupby(["year", "month", "district"], as_index=False)
           .size()
           .rename(columns={"size": "incidents"}))

    # Keep only valid months
    agg = agg[agg["month"].between(1, 12)].copy()
    # Sort chronologically within single year
    agg = agg.sort_values(["district", "year", "month"]).reset_index(drop=True)

    # 4) Feature engineering (with robust handling for small history)
    g = agg.groupby("district")["incidents"]
    agg["lag1"] = g.shift(1)
    # rolling mean on previous values; allow min_periods=1 so it won't drop rows
    agg["rolling3"] = g.shift(1).rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)

    # seasonality encodings
    agg["year_sin"] = np.sin(2 * np.pi * agg["month"] / 12)
    agg["year_cos"] = np.cos(2 * np.pi * agg["month"] / 12)

    # Require at least lag1 to exist; keep rows with lag1, but don't over-drop
    agg = agg.dropna(subset=["lag1"]).reset_index(drop=True)
    # Fill any remaining missing rolling3 with 0 as a last resort
    agg["rolling3"] = agg["rolling3"].fillna(0.0)

    if len(agg) == 0:
        raise ValueError(
            "After feature engineering, no rows left. "
            "Your dataset may have only 1 month per district. "
            "Ensure each district has ≥2 months to create lag features."
        )

    # 5) Build X/y
    X = agg[["month", "year", "lag1", "rolling3", "year_sin", "year_cos"]]
    y = agg["incidents"]

    # 6) Time-aware split (single-year -> row-wise chronological split)
    mask_test = time_aware_split(agg, test_size=0.2)
    # Safety: ensure both sides non-empty
    if mask_test.sum() == 0 and len(agg) > 1:
        mask_test.iloc[-1] = True
    if (~mask_test).sum() == 0 and len(agg) > 1:
        true_idx = mask_test[mask_test].index
        if len(true_idx) > 0:
            mask_test.iloc[true_idx[-1]] = False
        else:
            mask_test.iloc[-1] = False

    X_train, X_test = X[~mask_test], X[mask_test]
    y_train, y_test = y[~mask_test], y[mask_test]

    if len(X_train) == 0 or len(X_test) == 0:
        raise ValueError(
            f"Split produced empty set (train={len(X_train)}, test={len(X_test)}). "
            "Increase data or reduce test_size in time_aware_split()."
        )

    return X_train, X_test, y_train, y_test, agg

def time_aware_split(df: pd.DataFrame, test_size=0.2):
    """
    Robust time-based split for single-year data:
    - If >=2 years: last N years as test.
    - Else (your case): row-wise chronological split by (year, month) per dataset.
    Always leaves >=1 sample in train and test when possible.
    """
    n = len(df)
    if n == 0:
        return pd.Series([], dtype=bool, index=df.index)

    years = sorted(df["year"].unique())

    if len(years) >= 2:
        n_test_years = max(1, int(round(len(years) * test_size)))
        if n_test_years >= len(years):
            n_test_years = 1
        test_years = set(years[-n_test_years:])
        mask_test = df["year"].isin(test_years).copy()
    else:
        # single-year: choose last N rows (chronological)
        order_idx = df.sort_values(["year", "month"]).index
        n_test = max(1, int(round(n * test_size)))
        if n_test >= n:
            n_test = 1
        test_idx = set(order_idx[-n_test:])
        mask_test = df.index.to_series().isin(test_idx).copy()

    return mask_test
