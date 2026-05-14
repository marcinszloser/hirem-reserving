
# src/data_prep.py
# ============================================================
# Data preparation utilities
# ============================================================

import numpy as np
import pandas as pd


REQUIRED_COLS_DEFAULTS = {
    "claim_id": None,
    "dev_period": 0,
    "dev_age": 0,
    "cum_paid": 0.0,
    "incurred": 0.0,
    "case_reserve": 0.0,
    "open_k": 1,
}


def ensure_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure required columns exist and are sorted.
    Does NOT change semantics; it only adds missing columns with safe defaults.
    """
    df = df.copy()

    # add missing required columns
    for c, default in REQUIRED_COLS_DEFAULTS.items():
        if c not in df.columns:
            if default is None:
                raise ValueError(f"Missing required column '{c}' in input data.")
            df[c] = default

    # type cleanups
    df["claim_id"] = df["claim_id"].astype(int)
    df["dev_period"] = df["dev_period"].astype(int)

    df["dev_age"] = pd.to_numeric(df["dev_age"], errors="coerce").fillna(0).astype(int)
    df["cum_paid"] = pd.to_numeric(df["cum_paid"], errors="coerce").fillna(0.0).astype(float)
    df["incurred"] = pd.to_numeric(df["incurred"], errors="coerce").fillna(0.0).astype(float)

    if "case_reserve" not in df.columns or df["case_reserve"].isna().all():
        df["case_reserve"] = np.maximum(0.0, df["incurred"] - df["cum_paid"])
    else:
        df["case_reserve"] = pd.to_numeric(df["case_reserve"], errors="coerce").fillna(0.0).astype(float)

    df["open_k"] = pd.to_numeric(df["open_k"], errors="coerce").fillna((df["case_reserve"] > 0).astype(int)).astype(int)

    df = df.sort_values(["claim_id", "dev_period"]).reset_index(drop=True)
    return df


def last_snapshot(df: pd.DataFrame) -> pd.DataFrame:
    """
    Last available dev_period per claim_id.
    """
    return (
        df.sort_values(["claim_id", "dev_period"])
          .groupby("claim_id", as_index=False)
          .tail(1)
          .reset_index(drop=True)
    )
