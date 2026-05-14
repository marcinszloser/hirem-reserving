
# src/feature_sets.py# src = {"X", "y", "condition", "y_transform", "weight"}
import pandas as pd



ALLOWED_KINDS = {"X", "y", "condition", "y_transform", "weight"}


def load_feature_sets(input_file: str, sheet_name: str) -> dict:
    fs_df = pd.read_excel(input_file, sheet_name=sheet_name)
    cols = set(fs_df.columns)

    # DSL format: model/kind/value
    if {"model", "kind", "value"}.issubset(cols):
        df = fs_df.copy()
        df["model"] = df["model"].astype(str).str.strip()
        df["kind"] = df["kind"].astype(str).str.strip()
        df["value"] = df["value"].astype(str).str.strip()

        bad = sorted(set(df["kind"]) - ALLOWED_KINDS)
        if bad:
            raise ValueError(f"feature_sets: unsupported kind values {bad}. Allowed: {sorted(ALLOWED_KINDS)}")

        out = {}
        for m, g in df.groupby("model"):
            spec = {"X": [], "y": None, "condition": None, "y_transform": None, "weight": None}
            spec["X"] = g.loc[g["kind"] == "X", "value"].dropna().tolist()

            yv = g.loc[g["kind"] == "y", "value"].dropna().tolist()
            if len(yv) > 1:
                raise ValueError(f"feature_sets: model={m} multiple y definitions: {yv}")
            spec["y"] = yv[0] if yv else None

            cv = g.loc[g["kind"] == "condition", "value"].dropna().tolist()
            if len(cv) > 1:
                raise ValueError(f"feature_sets: model={m} multiple condition definitions: {cv}")
            spec["condition"] = cv[0] if cv else None

            tv = g.loc[g["kind"] == "y_transform", "value"].dropna().tolist()
            if len(tv) > 1:
                raise ValueError(f"feature_sets: model={m} multiple y_transform definitions: {tv}")
            spec["y_transform"] = tv[0] if tv else None

            wv = g.loc[g["kind"] == "weight", "value"].dropna().tolist()
            if len(wv) > 1:
                raise ValueError(f"feature_sets: model={m} multiple weight definitions: {wv}")
            spec["weight"] = wv[0] if wv else None

            out[m] = spec
        return out

    # Legacy format: model/feature
    if {"model", "feature"}.issubset(cols):
        out = (
            fs_df.dropna(subset=["model", "feature"])
            .groupby("model")["feature"]
            .apply(list)
            .to_dict()
        )
        return {m: {"X": feats, "y": None, "condition": None, "y_transform": None, "weight": None}
                for m, feats in out.items()}

    raise ValueError(f"feature_sets: expected columns (model,kind,value) or (model,feature). Have: {list(fs_df.columns)}")

