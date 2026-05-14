
# src/model_inspector.py
# ============================================================
# Model inspection & diagnostics utilities (HIREM-only)
# Fix: align design matrix columns to training columns (x_columns)
# ============================================================

import sys
import joblib
import numpy as np
import pandas as pd

from src.config import MODEL1_FILE, MODEL2_FILE, MODEL3_FILE, INPUT_FILE, TRAIN_SHEET
from src.data_prep import ensure_columns, last_snapshot
from src.feature_builder import build_X


MODEL_FILES = {
    "model1": MODEL1_FILE,
    "model2": MODEL2_FILE,
    "model3": MODEL3_FILE,
}


def _align_X_to_training_columns(X: pd.DataFrame, x_columns: list[str], context: str) -> pd.DataFrame:
    """
    Ensure X has exactly the columns used at fit time, in the same order.
    Missing columns are filled with zeros; extra columns are dropped.
    """
    if not x_columns:
        return X
    X2 = X.reindex(columns=x_columns, fill_value=0)
    # Safety: make sure numeric
    try:
        X2 = X2.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    except Exception:
        pass
    return X2


def load_model(model_key: str) -> dict:
    if model_key not in MODEL_FILES:
        raise ValueError(f"Unknown model key: {model_key}. Allowed: {list(MODEL_FILES.keys())}")

    pack = joblib.load(MODEL_FILES[model_key])

    # New HIREM-only contract:
    # - model
    # - features_used
    # - x_columns
    # - model_type
    # - y_name, y_transform, condition
    model = pack["model"]
    features = pack.get("features_used") or pack.get("features")  # fallback just in case
    x_columns = pack.get("x_columns", None)

    return {
        "pack": pack,
        "model": model,
        "features": features,
        "x_columns": x_columns,
        "model_type": pack.get("model_type"),
        "y_name": pack.get("y_name"),
        "y_transform": pack.get("y_transform"),
        "condition": pack.get("condition"),
    }


def print_model_structure(info: dict):
    print("\n================ MODEL STRUCTURE ================")
    print("Pipeline type:", type(info["model"]))
    print(info["model"])

    print("\nModel contract:")
    print("  model_type  =", info.get("model_type"))
    print("  y_name      =", info.get("y_name"))
    print("  y_transform =", info.get("y_transform"))
    print("  condition   =", info.get("condition"))

    print("\nFeatures used (from feature_sets):")
    for f in info["features"]:
        print("  -", f)

    if info["x_columns"] is not None:
        print(f"\nDesign matrix columns (#={len(info['x_columns'])}):")
        for c in info["x_columns"]:
            print("  -", c)


def print_coefficients(info: dict, top_n: int = 15):
    model = info["model"]
    model_type = info.get("model_type")
    x_cols = info.get("x_columns")

    if not hasattr(model, "named_steps"):
        print("\n(No named_steps – unexpected pipeline structure)")
        return

    est = model.named_steps.get("est")
    if est is None:
        print("\n(No estimator step 'est' found in pipeline)")
        return

    if x_cols is None:
        print("\n(No x_columns stored in pack – cannot map coefficients to feature names)")
        return

    print("\n================ MODEL COEFFICIENTS ================")

    if model_type == "logit":
        # binary logistic: coef_ shape (1, p)
        coefs = np.asarray(est.coef_).ravel()
        df = pd.DataFrame({
            "feature": x_cols,
            "coef": coefs,
            "odds_ratio": np.exp(coefs),
        }).sort_values("coef", ascending=False)

        print("\n(Logistic regression coefficients; exp(coef)=odds ratio)")
        print(df.head(top_n).to_string(index=False))

    elif model_type == "linlog":
        # linear regression on log(y)
        coefs = np.asarray(est.coef_).ravel()
        df = pd.DataFrame({
            "feature": x_cols,
            "coef_log_mean": coefs,
            "multiplier": np.exp(coefs),
        }).sort_values("coef_log_mean", ascending=False)

        print("\n(Linear regression on log(size); exp(coef)=multiplicative effect on mean size)")
        print(df.head(top_n).to_string(index=False))

    else:
        print(f"\n(Unknown model_type='{model_type}'. Skipping coefficient print.)")


def run_on_data(info: dict, df: pd.DataFrame, n_rows: int = 5, context: str = "inspect"):
    model = info["model"]
    feats = info["features"]
    x_cols = info.get("x_columns")
    model_type = info.get("model_type")

    print("\n================ MODEL OUTPUT SAMPLE ================")

    sample = df.iloc[:n_rows].copy()

    X = build_X(sample, feats, context)
    X = _align_X_to_training_columns(X, x_cols, context)

    if model_type == "logit":
        p = model.predict_proba(X)[:, 1]
        out = pd.DataFrame({"p_event": p})
        print(out.to_string(index=False))

    elif model_type == "linlog":
        log_mu = model.predict(X)
        mu = np.exp(log_mu)
        out = pd.DataFrame({"log_mu": log_mu, "expected_size": mu})
        print(out.to_string(index=False))

    else:
        preds = model.predict(X)
        print(pd.Series(preds).head(n_rows).to_string(index=False))


def main():
    if len(sys.argv) < 2:
        print("Usage: python -m src.model_inspector model1|model2|model3")
        sys.exit(1)

    model_key = sys.argv[1].strip()
    print(f"\n🔍 Inspecting {model_key} ...")

    info = load_model(model_key)

    print_model_structure(info)
    print_coefficients(info)

    # run on snapshot
    try:
        df = pd.read_excel(INPUT_FILE, sheet_name=TRAIN_SHEET, engine="openpyxl")
        df = ensure_columns(df)
        snap = last_snapshot(df)

        run_on_data(info, snap, n_rows=8, context=f"inspect {model_key}")

    except Exception as e:
        print("\n[!] Could not run model on data:", e)


if __name__ == "__main__":
    main()
