
# src/outputs/build_management_view.py
# =================================================-ready, audit-friendly)# ============================================================
# Requirements implemented:
# - Sheet "summary" with ONLY: Paid to date, RBNS-CL, RBNS-HIREM(MEAN), RBNS-ACTUAL
#   where ACTUAL is restricted to claims present in training_data (i.e. claim_ids in HIREM snapshot).
# - Claim-level: first columns always:
#   claim_id, paid_to_date, HIREM BE, actual_future_paid, diff, abs_diff, pct_diff,
#   then HIREM stats (quantiles, stdev, cv)
# - Chain Ladder: one readable sheet with sections and completed triangles:
#   observed incremental/cumulative + projected cumulative + projected incremental + factors + AY reserve summary
# - Models: one readable sheet with contract + features + x_columns count + top +/- coefficients
# - Re-enable metadata and consistent number formatting:
#   numbers "#,##0" and percents "0.0%"
# ============================================================

import pickle
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path
import joblib

from src.data_prep import ensure_columns
from src.feature_builder import build_X

from src.config import (
    SIM_RESERVE_CONFIG,
    MODEL1_FILE, MODEL2_FILE, MODEL3_FILE,
    INPUT_FILE,
    TRAIN_SHEET   
)


from sklearn.metrics import (
    log_loss,    roc_auc_score,
    brier_score_loss,
    mean_squared_error,
    mean_absolute_error,
    r2_score   # ✅ TO JEST BRAKUJĄCE
)


EXCEL_MAX_ROWS = 1_048_576


def _autosize(ws, df, start_col=0, max_width=34):
    for i, col in enumerate(df.columns):
        max_len = len(str(col))
        series = df.iloc[:, i]
        for v in series.head(200):
            l = len(str(v))
            if l > max_len:
                max_len = l
        ws.set_column(start_col + i, start_col + i, min(max_len + 2, max_width))


def _safe_quantile(x, q):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.quantile(x, q)) if len(x) else np.nan


def _try_load_full_data():
    try:
        return pd.read_excel(INPUT_FILE, sheet_name="full_data", engine="openpyxl")
    except Exception:
        return None


def _actual_by_claim_restricted(full_df, valuation_year: int, allowed_claim_ids: set):
    needed = {"claim_id", "calendar_year", "size"}
    if full_df is None or not needed.issubset(full_df.columns):
        return None

    df = full_df.copy()
    df["calendar_year"] = pd.to_numeric(df["calendar_year"], errors="coerce")
    df["size"] = pd.to_numeric(df["size"], errors="coerce").fillna(0.0)

    fut = df[(df["calendar_year"] > valuation_year) & (df["claim_id"].isin(list(allowed_claim_ids)))].copy()
    if len(fut) == 0:
        return pd.DataFrame({"claim_id": [], "actual_future_paid": []})

    return (fut.groupby("claim_id", as_index=False)["size"]
              .sum()
              .rename(columns={"size": "actual_future_paid"}))


def _projected_incremental_from_cumulative(proj_cum: pd.DataFrame) -> pd.DataFrame:
    if proj_cum is None or not isinstance(proj_cum, pd.DataFrame) or proj_cum.shape[1] == 0:
        return pd.DataFrame()
    cols = list(proj_cum.columns)
    inc = proj_cum.copy()
    inc[cols[0]] = proj_cum[cols[0]]
    for j in range(1, len(cols)):
        inc[cols[j]] = proj_cum[cols[j]] - proj_cum[cols[j-1]]
    return inc


def _load_model_pack(path):
    pack = joblib.load(path)
    model = pack["model"]
    x_cols = pack.get("x_columns", [])
    feats_used = pack.get("features_used", [])
    contract = {
        "model_type": pack.get("model_type"),
        "y_name": pack.get("y_name"),
        "y_transform": pack.get("y_transform"),
        "condition": pack.get("condition"),
        "training_rows": pack.get("training_rows"),
        "y_rate_or_mean": pack.get("y_rate_or_mean"),
        "sigma2_resid_log": pack.get("sigma2_resid_log"),
        "n_x_columns": len(x_cols) if x_cols is not None else None,
    }
    return pack, model, x_cols, feats_used, contract


def _align_X(X: pd.DataFrame, x_columns: list[str]) -> pd.DataFrame:
    if not x_columns:
        return X
    X2 = X.reindex(columns=x_columns, fill_value=0)
    return X2.apply(pd.to_numeric, errors="coerce").fillna(0.0)


def _top_coefficients(model, x_cols, model_type, top_n=12):
    if not hasattr(model, "named_steps"):
        return pd.DataFrame()
    est = model.named_steps.get("est")
    if est is None or not x_cols or not hasattr(est, "coef_"):
        return pd.DataFrame()

    coefs = np.asarray(est.coef_).ravel()

    if model_type == "logit":
        df = pd.DataFrame({
            "feature": x_cols,
            "coef": coefs,
            "odds_ratio": np.exp(coefs),
        }).sort_values("coef", ascending=False)
        top_pos = df.head(top_n).assign(which="top_positive")
        top_neg = df.tail(top_n).sort_values("coef", ascending=True).assign(which="top_negative")
        return pd.concat([top_pos, top_neg], axis=0).reset_index(drop=True)

    if model_type == "linlog":
        df = pd.DataFrame({
            "feature": x_cols,
            "coef_log_mean": coefs,
            "multiplier": np.exp(coefs),
        }).sort_values("coef_log_mean", ascending=False)
        top_pos = df.head(top_n).assign(which="top_positive")
        top_neg = df.tail(top_n).sort_values("coef_log_mean", ascending=True).assign(which="top_negative")
        return pd.concat([top_pos, top_neg], axis=0).reset_index(drop=True)

    return pd.DataFrame({"feature": x_cols, "coef": coefs}).head(top_n)


def _apply_condition(df: pd.DataFrame, condition: str) -> pd.DataFrame:
    if condition is None or str(condition).strip() == "":
        return df
    return df.query(condition, engine="python").copy()


def _model_diagnostics(model_name, pack, model, x_cols, feats_used, df_train: pd.DataFrame) -> pd.DataFrame:
    """
    In-sample diagnostics on training_data, filtered by model's condition.
    """
    model_type = pack.get("model_type")
    y_name = pack.get("y_name")
    condition = pack.get("condition")

    df_fit = _apply_condition(df_train, condition)

    if y_name not in df_fit.columns:
        return pd.DataFrame([{"model": model_name, "metric": "error", "value": f"missing y: {y_name}"}])

    y_raw = pd.to_numeric(df_fit[y_name], errors="coerce")

    X = build_X(df_fit, feats_used, f"diagnostics {model_name}")
    X = _align_X(X, x_cols)

    rows = []

    if model_type == "logit":
        y = y_raw.fillna(0).astype(int).values
        p = model.predict_proba(X)[:, 1]

        # metrics
        try:
            auc = roc_auc_score(y, p) if len(np.unique(y)) > 1 else np.nan
        except Exception:
            auc = np.nan
        try:
            ll = log_loss(y, p, labels=[0, 1])
        except Exception:
            ll = np.nan
        try:
            brier = brier_score_loss(y, p)
        except Exception:
            brier = np.nan
        pred = (p >= 0.5).astype(int)
        acc = float(np.mean(pred == y))

        # sanity distribution of p
        rows += [
            {"model": model_name, "metric": "AUC", "value": auc},
            {"model": model_name, "metric": "LogLoss", "value": ll},
            {"model": model_name, "metric": "Brier", "value": brier},
            {"model": model_name, "metric": "Accuracy@0.5", "value": acc},
            {"model": model_name, "metric": "p_event_mean", "value": float(np.mean(p))},
            {"model": model_name, "metric": "p_event_p50", "value": _safe_quantile(p, 0.50)},
            {"model": model_name, "metric": "p_event_p95", "value": _safe_quantile(p, 0.95)},
            {"model": model_name, "metric": "p_event_p99", "value": _safe_quantile(p, 0.99)},
        ]

    elif model_type == "linlog":
        # expects y_transform=log, so model predicts log(y)
        y_pos = y_raw.astype(float)
        y_pos = y_pos[y_pos > 0].values
        # align df_fit and X to positive y rows
        df_pos = df_fit[y_raw.astype(float) > 0].copy()
        Xp = build_X(df_pos, feats_used, f"diagnostics {model_name}")
        Xp = _align_X(Xp, x_cols)
        y_log = np.log(pd.to_numeric(df_pos[y_name], errors="coerce").astype(float).values)

        pred_log = model.predict(Xp)
        pred_mean = np.exp(pred_log)

        # metrics on log-scale
        r2 = r2_score(y_log, pred_log) if len(y_log) > 1 else np.nan
        rmse = float(np.sqrt(mean_squared_error(y_log, pred_log))) if len(y_log) > 1 else np.nan
        mae = float(mean_absolute_error(y_log, pred_log)) if len(y_log) > 1 else np.nan

        rows += [
            {"model": model_name, "metric": "R2_log", "value": r2},
            {"model": model_name, "metric": "RMSE_log", "value": rmse},
            {"model": model_name, "metric": "MAE_log", "value": mae},
            {"model": model_name, "metric": "pred_mean_p50", "value": _safe_quantile(pred_mean, 0.50)},
            {"model": model_name, "metric": "pred_mean_p95", "value": _safe_quantile(pred_mean, 0.95)},
            {"model": model_name, "metric": "pred_mean_p99", "value": _safe_quantile(pred_mean, 0.99)},
            {"model": model_name, "metric": "y_mean_p50", "value": _safe_quantile(np.exp(y_log), 0.50)},
            {"model": model_name, "metric": "y_mean_p95", "value": _safe_quantile(np.exp(y_log), 0.95)},
            {"model": model_name, "metric": "y_mean_p99", "value": _safe_quantile(np.exp(y_log), 0.99)},
        ]
    else:
        rows.append({"model": model_name, "metric": "note", "value": f"unsupported model_type={model_type}"})

    return pd.DataFrame(rows)


def main():
    raw_file = SIM_RESERVE_CONFIG["raw_output_file"]
    out_excel = SIM_RESERVE_CONFIG["out_file"]
    Q_LEVELS = SIM_RESERVE_CONFIG.get("quantiles", [0.5, 0.75, 0.9, 0.95])

    include_trace = bool(SIM_RESERVE_CONFIG.get("include_trace_long", True))
    sheet_trace = SIM_RESERVE_CONFIG.get("sheet_trace_long", "trace_long")

    with open(raw_file, "rb") as f:
        raw = pickle.load(f)

    hirem = raw["hirem"]
    cl = raw.get("chain_ladder", None)
    actual = raw.get("actual", {})
    meta = raw.get("meta", {})

    valuation_year = int(meta.get("valuation_year"))
    future_paid_mc = np.asarray(hirem["future_paid_mc"])
    portfolio_mc = np.asarray(hirem["portfolio_mc"])
    paid_to_date = np.asarray(hirem.get("paid_to_date", np.zeros(future_paid_mc.shape[1])))
    claim_ids = np.asarray(hirem["claim_ids"]).astype(int)
    trace_long = hirem.get("trace_long", None)

    n_sim = int(future_paid_mc.shape[0])
    n_claims = int(future_paid_mc.shape[1])

    allowed_claim_ids = set(map(int, claim_ids.tolist()))
    full_df = _try_load_full_data()
    actual_by_claim = _actual_by_claim_restricted(full_df, valuation_year, allowed_claim_ids)

    actual_total = float(actual_by_claim["actual_future_paid"].sum()) if isinstance(actual_by_claim, pd.DataFrame) else np.nan

    paid_port = float(np.sum(paid_to_date))
    hirem_mean = float(np.mean(portfolio_mc))
    cl_port = float(cl["portfolio_reserve"]) if cl is not None else np.nan

    # summary
    summary = pd.DataFrame([
        {"Metric": "Paid to date", "Value": paid_port},
        {"Metric": "RBNS - CL", "Value": cl_port},
        {"Metric": "RBNS - HIREM (MEAN)", "Value": hirem_mean},
        {"Metric": "RBNS - ACTUAL", "Value": actual_total},
    ])

    # claim_level with fixed leading columns
    claim_mean = future_paid_mc.mean(axis=0)
    claim_sd = future_paid_mc.std(axis=0, ddof=1) if n_sim > 1 else np.zeros(n_claims)
    
    
    claim_cv = np.divide(
        claim_sd,
        claim_mean,
        out=np.full_like(claim_sd, np.nan, dtype=float),
        where=claim_mean > 1e-12
    )



    claim_level = pd.DataFrame({
        "claim_id": claim_ids,
        "paid_to_date": paid_to_date.astype(float),
        "hirem_be_future_paid": claim_mean.astype(float),
    })

    if isinstance(actual_by_claim, pd.DataFrame):
        claim_level = claim_level.merge(actual_by_claim, on="claim_id", how="left")
        claim_level["actual_future_paid"] = claim_level["actual_future_paid"].fillna(0.0)
    else:
        claim_level["actual_future_paid"] = np.nan

    claim_level["diff_hirem_minus_actual"] = claim_level["hirem_be_future_paid"] - claim_level["actual_future_paid"]
    claim_level["abs_diff"] = claim_level["diff_hirem_minus_actual"].abs()
    claim_level["pct_diff"] = np.where(
        claim_level["actual_future_paid"] > 0,
        claim_level["diff_hirem_minus_actual"] / claim_level["actual_future_paid"],
        np.nan
    )

    claim_level["hirem_q50"] = np.quantile(future_paid_mc, 0.50, axis=0)
    claim_level["hirem_q75"] = np.quantile(future_paid_mc, 0.75, axis=0)
    claim_level["hirem_q90"] = np.quantile(future_paid_mc, 0.90, axis=0)
    claim_level["hirem_q95"] = np.quantile(future_paid_mc, 0.95, axis=0)
    claim_level["hirem_q99"] = np.quantile(future_paid_mc, 0.99, axis=0)
    claim_level["hirem_stdev"] = claim_sd
    claim_level["hirem_cv"] = claim_cv

    claim_cols = [
        "claim_id", "paid_to_date",
        "hirem_be_future_paid", "actual_future_paid",
        "diff_hirem_minus_actual", "abs_diff", "pct_diff",
        "hirem_q50", "hirem_q75", "hirem_q90", "hirem_q95", "hirem_q99",
        "hirem_stdev", "hirem_cv"
    ]
    claim_level = claim_level[claim_cols]

    # hirem stats sheet (separate)
    hirem_dist = pd.DataFrame({
        "metric": ["n_sim", "mean", "stdev", "cv"] + [f"q{int(q*100)}" for q in Q_LEVELS] + ["q99", "min", "max"],
        "value": [
            n_sim,
            float(np.mean(portfolio_mc)),
            float(np.std(portfolio_mc, ddof=1) if n_sim > 1 else 0.0),
            float(np.std(portfolio_mc, ddof=1) / np.mean(portfolio_mc)) if np.mean(portfolio_mc) else np.nan,
        ] + [float(np.quantile(portfolio_mc, q)) for q in Q_LEVELS] + [
            float(np.quantile(portfolio_mc, 0.99)),
            float(np.min(portfolio_mc)),
            float(np.max(portfolio_mc)),
        ]
    })

    # CL blocks
    if cl is not None:
        inc_obs = cl.get("incremental_triangle")
        cum_obs = cl.get("cumulative_triangle")
        cum_proj = cl.get("projected_triangle")
        inc_proj = _projected_incremental_from_cumulative(cum_proj) if isinstance(cum_proj, pd.DataFrame) else pd.DataFrame()
        factors = cl.get("development_factors")
        res_by_ay = cl.get("reserve_by_reporting_year")

        # AY summary
        if isinstance(cum_proj, pd.DataFrame) and isinstance(cum_obs, pd.DataFrame):
            ultimate = cum_proj.iloc[:, -1]
            latest_obs = cum_obs.apply(lambda r: r.dropna().iloc[-1] if r.dropna().shape[0] > 0 else 0.0, axis=1)
            ay_df = pd.DataFrame({
                "reporting_year": ultimate.index.astype(int),
                "latest_observed_cum": latest_obs.values,
                "ultimate_cum": ultimate.values,
                "reserve": ultimate.values - latest_obs.values,
            })
        else:
            ay_df = pd.DataFrame()
    else:
        inc_obs = cum_obs = cum_proj = inc_proj = factors = res_by_ay = ay_df = None

    # Models inspector-like (single sheet)
    df_train = pd.read_excel(INPUT_FILE, sheet_name=TRAIN_SHEET, engine="openpyxl")
    df_train = ensure_columns(df_train)

    models_contract_rows = []
    models_features_rows = []
    models_coefs_rows = []
    models_diag_rows = []

    for key, path in [("model1", MODEL1_FILE), ("model2", MODEL2_FILE), ("model3", MODEL3_FILE)]:
        pack, model, x_cols, feats_used, contract = _load_model_pack(path)
        models_contract_rows.append({"model": key, **contract})

        for ftr in feats_used:
            models_features_rows.append({"model": key, "feature_sets_X": ftr})

        coef_df = _top_coefficients(model, x_cols, contract.get("model_type"), top_n=12)
        if len(coef_df) > 0:
            coef_df.insert(0, "model", key)
            models_coefs_rows.append(coef_df)

        diag_df = _model_diagnostics(key, pack, model, x_cols, feats_used, df_train)
        models_diag_rows.append(diag_df)

    models_contract = pd.DataFrame(models_contract_rows)
    models_features = pd.DataFrame(models_features_rows)
    models_coefs = pd.concat(models_coefs_rows, axis=0).reset_index(drop=True) if len(models_coefs_rows) else pd.DataFrame()
    models_diag = pd.concat(models_diag_rows, axis=0).reset_index(drop=True) if len(models_diag_rows) else pd.DataFrame()

    meta_df = pd.DataFrame({
        "key": list(meta.keys()) + ["built_at", "raw_file"],
        "value": list(meta.values()) + [datetime.now().strftime("%Y-%m-%d %H:%M:%S"), raw_file]
    })

    # Write Excel
    Path(out_excel).parent.mkdir(parents=True, exist_ok=True)

    with pd.ExcelWriter(out_excel, engine="xlsxwriter") as writer:
        wb = writer.book

        fmt_int = wb.add_format({"num_format": "#,##0"})
        fmt_pct = wb.add_format({"num_format": "0.0%"})
        fmt_dec2 = wb.add_format({"num_format": "#,##0.00"})  # ✅ requested: coef/ratio/multiplier
        fmt_header = wb.add_format({"bold": True, "border": 1, "align": "center", "valign": "vcenter", "bg_color": "#D9E1F2"})
        fmt_section = wb.add_format({"bold": True, "font_size": 12, "bg_color": "#F2F2F2"})
        fmt_red = wb.add_format({"font_color": "red"})
        fmt_green = wb.add_format({"font_color": "green"})

        # summary
        summary.to_excel(writer, sheet_name="summary", index=False)
        ws = writer.sheets["summary"]
        ws.freeze_panes(1, 0)
        _autosize(ws, summary)
        if "Value" in summary.columns:
            j = summary.columns.get_loc("Value")
            ws.set_column(j, j, 22, fmt_int)

        # claim_level
        claim_level.to_excel(writer, sheet_name="claim_level", index=False)
        ws = writer.sheets["claim_level"]
        ws.freeze_panes(1, 0)
        _autosize(ws, claim_level)

        for col in claim_level.columns:
            j = claim_level.columns.get_loc(col)
            if col in {"pct_diff", "hirem_cv"}:
                ws.set_column(j, j, 16, fmt_pct)
            elif col != "claim_id":
                ws.set_column(j, j, 18, fmt_int)

        # diff coloring
        j = claim_level.columns.get_loc("diff_hirem_minus_actual")
        ws.conditional_format(1, j, min(len(claim_level), EXCEL_MAX_ROWS-1), j,
                              {"type": "cell", "criteria": ">", "value": 0, "format": fmt_red})
        ws.conditional_format(1, j, min(len(claim_level), EXCEL_MAX_ROWS-1), j,
                              {"type": "cell", "criteria": "<", "value": 0, "format": fmt_green})

        # hirem_distribution
        hirem_dist.to_excel(writer, sheet_name="hirem_distribution", index=False)
        ws = writer.sheets["hirem_distribution"]
        ws.freeze_panes(1, 0)
        _autosize(ws, hirem_dist)
        if "value" in hirem_dist.columns:
            j = hirem_dist.columns.get_loc("value")
            ws.set_column(j, j, 22, fmt_int)

        # chain_ladder single sheet with sections
        ws_cl = wb.add_worksheet("chain_ladder")
        writer.sheets["chain_ladder"] = ws_cl
        r = 0
        ws_cl.write(r, 0, "CHAIN LADDER – SUMMARY", fmt_section); r += 1
        pd.DataFrame([{"RBNS_CL": cl_port, "valuation_year": valuation_year}]).to_excel(writer, sheet_name="chain_ladder", startrow=r, startcol=0, index=False)
        r += 4

        if factors is not None and isinstance(factors, pd.DataFrame):
            ws_cl.write(r, 0, "Development factors", fmt_section); r += 1
            factors.to_excel(writer, sheet_name="chain_ladder", startrow=r, startcol=0, index=False)
            r += len(factors) + 2

        if ay_df is not None and isinstance(ay_df, pd.DataFrame) and len(ay_df) > 0:
            ws_cl.write(r, 0, "AY summary (ultimate / paid / reserve)", fmt_section); r += 1
            ay_df.to_excel(writer, sheet_name="chain_ladder", startrow=r, startcol=0, index=False)
            r += len(ay_df) + 2

        # reserve_by_ay raw
        if res_by_ay is not None:
            if isinstance(res_by_ay, pd.Series):
                df_res = res_by_ay.rename("reserve").reset_index().rename(columns={"index": "reporting_year"})
            else:
                df_res = res_by_ay.reset_index()
            ws_cl.write(r, 0, "Reserve by reporting_year (CL output)", fmt_section); r += 1
            df_res.to_excel(writer, sheet_name="chain_ladder", startrow=r, startcol=0, index=False)
            r += len(df_res) + 2

        if isinstance(inc_obs, pd.DataFrame):
            ws_cl.write(r, 0, "Observed incremental triangle", fmt_section); r += 1
            inc_obs.to_excel(writer, sheet_name="chain_ladder", startrow=r, startcol=0)
            r += len(inc_obs) + 3

        if isinstance(cum_obs, pd.DataFrame):
            ws_cl.write(r, 0, "Observed cumulative triangle", fmt_section); r += 1
            cum_obs.to_excel(writer, sheet_name="chain_ladder", startrow=r, startcol=0)
            r += len(cum_obs) + 3

        if isinstance(cum_proj, pd.DataFrame):
            ws_cl.write(r, 0, "Projected cumulative triangle (completed)", fmt_section); r += 1
            cum_proj.to_excel(writer, sheet_name="chain_ladder", startrow=r, startcol=0)
            r += len(cum_proj) + 3

        if isinstance(inc_proj, pd.DataFrame) and len(inc_proj) > 0:
            ws_cl.write(r, 0, "Projected incremental triangle (completed)", fmt_section); r += 1
            inc_proj.to_excel(writer, sheet_name="chain_ladder", startrow=r, startcol=0)
            r += len(inc_proj) + 3

        ws_cl.set_column(0, 0, 26)
        ws_cl.set_column(1, 60, 18, fmt_int)

        # models single sheet + diagnostics
        ws_m = wb.add_worksheet("models")
        writer.sheets["models"] = ws_m
        r = 0

        ws_m.write(r, 0, "MODELS – CONTRACT", fmt_section); r += 1
        models_contract.to_excel(writer, sheet_name="models", startrow=r, startcol=0, index=False)
        r += len(models_contract) + 2

        ws_m.write(r, 0, "MODELS – DIAGNOSTICS (in-sample)", fmt_section); r += 1
        models_diag.to_excel(writer, sheet_name="models", startrow=r, startcol=0, index=False)
        r += len(models_diag) + 2

        ws_m.write(r, 0, "MODELS – FEATURES (from feature_sets)", fmt_section); r += 1
        models_features.to_excel(writer, sheet_name="models", startrow=r, startcol=0, index=False)
        r += len(models_features) + 2

        if len(models_coefs) > 0:
            ws_m.write(r, 0, "MODELS – TOP COEFFICIENTS (+/-)", fmt_section); r += 1
            models_coefs.to_excel(writer, sheet_name="models", startrow=r, startcol=0, index=False)
            r += len(models_coefs) + 2

        # format models sheet: coefficients with 2 decimals
        ws_m.set_column(0, 0, 12)
        ws_m.set_column(1, 1, 26)
        ws_m.set_column(2, 20, 18)

        # apply numeric formats on models sheet by column headers if present
        # (we don't know exact column positions after stacking blocks, so we do broad formatting)
        # You will still get 2 decimals for coef/ratio/multiplier because those columns are in the coef table.
        # For safety, set whole columns C..H as 2-decimals.
        ws_m.set_column(2, 8, 18, fmt_dec2)

        # metadata
        meta_df.to_excel(writer, sheet_name="metadata", index=False)
        ws = writer.sheets["metadata"]
        ws.freeze_panes(1, 0)
        _autosize(ws, meta_df)
        ws.set_column(1, 1, 46)

        # trace
        if include_trace and isinstance(trace_long, pd.DataFrame) and len(trace_long) > 0:
            tr = trace_long
            if len(tr) > EXCEL_MAX_ROWS:
                tr = tr.head(EXCEL_MAX_ROWS)
            tr.to_excel(writer, sheet_name=sheet_trace, index=False)

    print("✅ Excel saved:", out_excel)
    print(f"ℹ️ valuation_year: {valuation_year}")



if __name__ == "__main__":
    main()
