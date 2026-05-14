
# src/train_layer.py# as np
import os
import numpy as np

import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression

from src.config import INPUT_FILE, TRAIN_SHEET, FEATURE_SET_SHEET, OUTPUT_DIR
from src.feature_sets import load_feature_sets
from src.data_prep import ensure_columns
from src.feature_builder import build_X


def _apply_condition(df: pd.DataFrame, condition: str, context: str) -> pd.DataFrame:
    if condition is None or str(condition).strip() == "":
        return df
    try:
        return df.query(condition, engine="python").copy()
    except Exception as e:
        raise ValueError(f"[{context}] Failed to apply condition '{condition}'. Error: {e}")


def train_layer(model_name: str, out_file: str, model_type: str):
    """
    model_type:
      - 'logit'  : Logistic regression for binary outcome
      - 'linlog' : Linear regression on log(y) (severity model)
    """

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ----------------------------
    # Load & prepare data
    # ----------------------------
    df = pd.read_excel(INPUT_FILE, sheet_name=TRAIN_SHEET, engine="openpyxl")
    df = ensure_columns(df)

    specs = load_feature_sets(INPUT_FILE, FEATURE_SET_SHEET)
    if model_name not in specs:
        raise ValueError(f"Model '{model_name}' not found in feature_sets.")

    spec = specs[model_name]
    X_feats     = spec["X"]
    y_name      = spec["y"]
    condition   = spec["condition"]
    y_transform = spec["y_transform"]
    weight_col  = spec["weight"]

    if not y_name:
        raise ValueError(f"[{model_name}] Missing y definition (kind='y') in feature_sets.")

    df_fit = _apply_condition(df, condition, f"train {model_name}")

    if y_name not in df_fit.columns:
        raise ValueError(f"[{model_name}] y column '{y_name}' not found in training_data.")

    y_raw = pd.to_numeric(df_fit[y_name], errors="coerce")

    # ----------------------------
    # Select estimator and target
    # ----------------------------
    if model_type == "logit":
        y = y_raw.fillna(0).astype(int).values
        est = LogisticRegression(max_iter=2000)

    elif model_type == "linlog":
        if str(y_transform).lower() != "log":
            raise ValueError(f"[{model_name}] linlog requires y_transform='log'.")
        y_raw = y_raw.astype(float)
        if (y_raw <= 0).any():
            raise ValueError(f"[{model_name}] linlog requires y > 0 after filtering.")
        y = np.log(y_raw.values)
        est = LinearRegression()

    else:
        raise ValueError(f"Unknown model_type '{model_type}'")

    # ----------------------------
    # Optional weights
    # ----------------------------
    sample_weight = None
    if weight_col:
        if weight_col not in df_fit.columns:
            raise ValueError(f"[{model_name}] weight column '{weight_col}' not found.")
        sample_weight = (
            pd.to_numeric(df_fit[weight_col], errors="coerce")
              .fillna(1.0)
              .values
        )

    # ----------------------------
    # Build design matrix
    # ----------------------------
    X = build_X(df_fit, X_feats, f"train {model_name}")
    x_columns = list(X.columns)

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("est", est)
    ])

    if sample_weight is None:
        pipe.fit(X, y)
    else:
        pipe.fit(X, y, est__sample_weight=sample_weight)

    sigma2 = None
    if model_type == "linlog":
        resid = y - pipe.predict(X)
        sigma2 = float(np.var(resid, ddof=1))

    # ----------------------------
    # Save model pack
    # ----------------------------
    pack = {
        "model": pipe,
        "model_type": model_type,
        "y_name": y_name,
        "y_transform": y_transform,
        "condition": condition,
        "features_used": X_feats,
        "x_columns": x_columns,
        "training_rows": int(len(df_fit)),
        "y_rate_or_mean": float(np.mean(y)),
        "sigma2_resid_log": sigma2,
    }

    joblib.dump(pack, out_file)

    print(f"✅ {model_name} trained & saved: {out_file}")
    print(f"   y = {y_name}, transform = {y_transform}")
    print(f"   condition = {condition}")
    print(f"   X = {X_feats}")
    print(f"   #X columns = {len(x_columns)}")

