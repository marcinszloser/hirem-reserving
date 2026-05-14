
# src/feature_builder.py
# ============================================================
# build_X: creates design matrix for models.
# Supports:
#  - standard columns in df
#  - categorical features via C(col)
#  - OPTIONAL dynamic state features via src/state_features.py
#    (safe: if not present, simply disabled)
# ============================================================

import pandas as pd

# ✅ Safe import: if state_features was removed / not used, we continue with empty registry
try:
    from src.state_features import STATE_FEATURES as _STATE_FEATURES  # type: ignore
except Exception:
    _STATE_FEATURES = {}  # no dynamic features available


def build_X(df: pd.DataFrame, feature_list: list, context: str = "") -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)

    for f in feature_list:

        # --------------------------------------------------
        # Categorical feature: C(col)
        # --------------------------------------------------
        if isinstance(f, str) and f.startswith("C(") and f.endswith(")"):
            col = f[2:-1]

            if col not in df.columns:
                raise KeyError(
                    f"[{context}] Categorical base column '{col}' "
                    f"not found in dataframe. Available columns: {list(df.columns)}"
                )

            dummies = pd.get_dummies(df[col], prefix=col, drop_first=False)
            X = pd.concat([X, dummies], axis=1)
            continue

        # --------------------------------------------------
        # Plain column from df
        # --------------------------------------------------
        if f in df.columns:
            X[f] = df[f]
            continue

        # --------------------------------------------------
        # Optional dynamic state feature
        # --------------------------------------------------
        if f in _STATE_FEATURES:
            X[f] = _STATE_FEATURES[f](df)
            continue

        # --------------------------------------------------
        # Unknown feature
        # --------------------------------------------------
        raise KeyError(
            f"[{context}] Feature '{f}' not found as a column "
            f"and not defined as a state feature. "
            f"Available columns: {list(df.columns)}. "
            f"Known state features: {list(_STATE_FEATURES.keys())}."
        )

    return X
