
# src/simulate_reserve.py
# ================================================= advance_time runs FIRST so step=1 is k->k+1# ============================================================
# - Chain Ladder computed on training_data (upper triangle)
# - Actual computed on full_data (calendar_year > valuation_year)
#   + also "restricted" actual limited to claims present in snapshot/training
#
# Output saved to SIM_RESERVE_CONFIG["raw_output_file"] as a dict:
#   { "hirem": {...}, "chain_ladder": {...}, "actual": {...}, "meta": {...} }
# ============================================================

import os
import pickle
import numpy as np
import pandas as pd
import joblib
from datetime import datetime

from src.config import (
    INPUT_FILE, TRAIN_SHEET, OUTPUT_DIR, RANDOM_SEED,
    MODEL1_FILE, MODEL2_FILE, MODEL3_FILE,
    SIM_RESERVE_CONFIG
)
from src.data_prep import ensure_columns, last_snapshot
from src.engine.executor import PipelineExecutor
from src.engine.steps_hirem import REGISTRY
from src.engine.step_base import StepContext

FULL_SHEET = "full_data"  # optional sheet for ACTUAL backtest


# ------------------------------------------------------------
# Helpers: ensure time columns
# ------------------------------------------------------------

def _ensure_time_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure the dataset has:
      - development_year (int): dev year since reporting, 1,2,...
      - reporting_year (int): calendar year of reporting (e.g. 2018)
      - calendar_year (int): reporting_year + development_year - 1
    Uses fallbacks:
      - development_year <- dev_period (if missing)
      - calendar_year <- reporting_year + development_year - 1 (if missing)
      - reporting_year <- calendar_year - development_year + 1 (if missing)
    """
    df = df.copy()

    # development_year
    if "development_year" not in df.columns:
        if "dev_period" in df.columns:
            df["development_year"] = pd.to_numeric(df["dev_period"], errors="coerce").fillna(0).astype(int)
        elif "dev_year" in df.columns:
            df["development_year"] = pd.to_numeric(df["dev_year"], errors="coerce").fillna(0).astype(int)
        else:
            raise ValueError("Missing development axis: need 'development_year' or 'dev_period' (or 'dev_year').")

    # reporting_year
    if "reporting_year" not in df.columns:
        if "rep.year" in df.columns:
            df["reporting_year"] = pd.to_numeric(df["rep.year"], errors="coerce").fillna(0).astype(int)
        elif "calendar_year" in df.columns:
            df["reporting_year"] = (
                pd.to_numeric(df["calendar_year"], errors="coerce").fillna(0).astype(int)
                - pd.to_numeric(df["development_year"], errors="coerce").fillna(0).astype(int)
                + 1
            )
        else:
            raise ValueError("Missing 'reporting_year' and cannot infer it (no 'calendar_year').")

    # calendar_year
    if "calendar_year" not in df.columns:
        df["calendar_year"] = (
            pd.to_numeric(df["reporting_year"], errors="coerce").fillna(0).astype(int)
            + pd.to_numeric(df["development_year"], errors="coerce").fillna(0).astype(int)
            - 1
        )

    return df


# ------------------------------------------------------------
# Chain Ladder helpers
# ------------------------------------------------------------

def _build_incremental_triangle_with_nan(training_df: pd.DataFrame, valuation_year: int) -> pd.DataFrame:
    """
    Build incremental triangle (reporting_year x development_year) from training_df.
    Cells after valuation_year are set to NaN (unobserved), not 0.
    Observed but missing cells are 0.
    """
    tri = (
        training_df
        .groupby(["reporting_year", "development_year"])["size"]
        .sum()
        .unstack()
        .sort_index()
    )

    # Make development columns complete 1..max
    if tri.shape[1] > 0:
        max_dev = int(np.nanmax(tri.columns))
        tri = tri.reindex(columns=list(range(1, max_dev + 1)))

    # Mark unobserved cells as NaN using calendar_year = reporting_year + development_year - 1
    for ry in tri.index:
        for dy in tri.columns:
            cal = int(ry) + int(dy) - 1
            if cal > valuation_year:
                tri.loc[ry, dy] = np.nan

    # Fill observed NaNs with 0
    for ry in tri.index:
        for dy in tri.columns:
            cal = int(ry) + int(dy) - 1
            if cal <= valuation_year and pd.isna(tri.loc[ry, dy]):
                tri.loc[ry, dy] = 0.0

    return tri.astype(float)


def _chain_ladder(incr: pd.DataFrame, valuation_year: int) -> dict:
    """
    Classical Chain Ladder on incremental triangle with NaNs for unobserved cells.
    Returns:
      - incremental_triangle (observed)
      - cumulative_triangle (observed)
      - projected_triangle (projected cumulative)
      - development_factors
      - reserve_by_reporting_year
      - portfolio_reserve
    """
    incr = incr.copy()

    # observed cumulative: cumsum on filled zeros, then re-mask unobserved to NaN
    cum = incr.fillna(0.0).cumsum(axis=1)
    for ry in cum.index:
        for dy in cum.columns:
            cal = int(ry) + int(dy) - 1
            if cal > valuation_year:
                cum.loc[ry, dy] = np.nan

    cols = list(cum.columns)

    # development factors
    factors = []
    for j in range(len(cols) - 1):
        c_j = cols[j]
        c_n = cols[j + 1]
        mask = cum[c_j].notna() & cum[c_n].notna()
        den = cum.loc[mask, c_j].sum()
        num = cum.loc[mask, c_n].sum()
        f = (num / den) if den > 0 else np.nan
        factors.append(f)

    factors = np.array(factors, dtype=float)
    factors_df = pd.DataFrame({"development_step": list(range(1, len(factors) + 1)), "factor": factors})

    # project cumulative triangle forward
    proj = cum.copy()
    for j in range(len(cols) - 1):
        f = factors[j]
        if not np.isfinite(f) or f <= 0:
            continue
        c_j = cols[j]
        c_n = cols[j + 1]
        mask = proj[c_n].isna() & proj[c_j].notna()
        proj.loc[mask, c_n] = proj.loc[mask, c_j] * f

    # ensure full cascade (repeat pass)
    for j in range(len(cols) - 1):
        f = factors[j]
        if not np.isfinite(f) or f <= 0:
            continue
        c_j = cols[j]
        c_n = cols[j + 1]
        mask = proj[c_n].isna() & proj[c_j].notna()
        proj.loc[mask, c_n] = proj.loc[mask, c_j] * f

    ultimate = proj[cols[-1]]
    latest_obs = cum.apply(lambda r: r.dropna().iloc[-1] if r.dropna().shape[0] > 0 else 0.0, axis=1)

    reserve_by_ay = ultimate - latest_obs
    portfolio_reserve = float(np.nansum(reserve_by_ay.values))

    return {
        "incremental_triangle": incr,
        "cumulative_triangle": cum,
        "projected_triangle": proj,
        "development_factors": factors_df,
        "reserve_by_reporting_year": reserve_by_ay,
        "portfolio_reserve": portfolio_reserve,
    }


# ------------------------------------------------------------
# Actual helpers
# ------------------------------------------------------------

def _compute_actual(full_df: pd.DataFrame, valuation_year: int, allowed_claim_ids: set | None = None) -> dict:
    """
    Compute ACTUAL future paid after valuation_year.
    If allowed_claim_ids is provided, restrict to those claim_ids (no new claims after valuation).
    Returns portfolio total and triangle.
    """
    df = full_df.copy()
    df = _ensure_time_columns(df)

    df["size"] = pd.to_numeric(df["size"], errors="coerce").fillna(0.0)

    actual_df = df[df["calendar_year"] > valuation_year].copy()
    if allowed_claim_ids is not None:
        actual_df = actual_df[actual_df["claim_id"].isin(list(allowed_claim_ids))].copy()

    if len(actual_df) == 0:
        return {"portfolio": 0.0, "triangle": pd.DataFrame()}

    portfolio = float(actual_df["size"].sum())

    tri = (
        actual_df
        .groupby(["reporting_year", "development_year"])["size"]
        .sum()
        .unstack(fill_value=0.0)
        .sort_index()
    )

    return {"portfolio": portfolio, "triangle": tri}


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    rng = np.random.default_rng(RANDOM_SEED)

    # config
    N_SIM = int(SIM_RESERVE_CONFIG["n_sim"])
    HORIZON = int(SIM_RESERVE_CONFIG["horizon"])
    TRACE_MC_LIMIT = int(SIM_RESERVE_CONFIG.get("trace_mc_limit", 0))
    MAX_TRACE_ROWS = int(SIM_RESERVE_CONFIG.get("max_trace_rows", 250000))
    RAW_FILE = SIM_RESERVE_CONFIG["raw_output_file"]

    STEP_NAMES = SIM_RESERVE_CONFIG.get("process_steps", ["advance_time", "model1", "model2", "model3", "trace"])

    # ------------------------------------------------------------
    # Load training_data and ensure columns
    # ------------------------------------------------------------
    training_df = pd.read_excel(INPUT_FILE, sheet_name=TRAIN_SHEET, engine="openpyxl")
    training_df = ensure_columns(training_df)
    training_df = _ensure_time_columns(training_df)

    if "size" not in training_df.columns:
        raise ValueError("training_data must contain 'size' (incremental payments) for CL and ACTUAL.")

    # valuation year inferred from training_data
    valuation_year = int(training_df["calendar_year"].max())

    # snapshot (valuation date)
    snapshot_df = training_df[training_df["calendar_year"] == valuation_year].copy()
    if len(snapshot_df) == 0:
        raise ValueError(f"No rows in training_data for calendar_year == {valuation_year}")

    # one row per claim at valuation
    snap0 = last_snapshot(snapshot_df).copy()

    claim_ids = snap0["claim_id"].astype(int).values
    n_claims = len(snap0)

    # paid_to_date at valuation (cum_paid)
    paid_to_date = snap0.get("cum_paid", pd.Series(np.zeros(n_claims))).values.astype(float)

    # ensure state columns
    snap0["closed"] = False
    snap0["payment_k"] = 0.0
    if "open_k" not in snap0.columns:
        snap0["open_k"] = 1

    # ------------------------------------------------------------
    # Load models (packs from train_layer)
    # IMPORTANT: packs store features_used, steps expect pack["features"]
    # ------------------------------------------------------------
    p1 = joblib.load(MODEL1_FILE)
    p2 = joblib.load(MODEL2_FILE)
    p3 = joblib.load(MODEL3_FILE)

    models = {
        "model1": {"model": p1["model"], "features": p1["features_used"], "x_columns": p1.get("x_columns")},
        "model2": {"model": p2["model"], "features": p2["features_used"], "x_columns": p2.get("x_columns")},
        "model3": {"model": p3["model"], "features": p3["features_used"], "x_columns": p3.get("x_columns")},
    }

    # ------------------------------------------------------------
    # Executor: reorder steps so advance_time runs FIRST and trace last
    # ------------------------------------------------------------
    ordered_step_names = []
    if "advance_time" in STEP_NAMES:
        ordered_step_names.append("advance_time")
    for name in STEP_NAMES:
        if name not in {"advance_time", "trace"}:
            ordered_step_names.append(name)
    if "trace" in STEP_NAMES:
        ordered_step_names.append("trace")

    steps = [REGISTRY[name] for name in ordered_step_names]
    executor = PipelineExecutor(steps)

    # ------------------------------------------------------------
    # Monte Carlo loop
    # ------------------------------------------------------------
    reserves = np.zeros((N_SIM, n_claims))
    portfolio_reserve = np.zeros(N_SIM)
    trace_rows = []

    for mc_id in range(N_SIM):
        state = snap0.copy()
        future_paid = np.zeros(n_claims, dtype=float)

        for step in range(1, HORIZON + 1):
            # if all closed -> stop
            if not (~state["closed"]).any():
                break

            # reset incremental payment for ALL claims each step
            state["payment_k"] = 0.0

            ctx = StepContext(
                rng=rng,
                models=models,
                config=SIM_RESERVE_CONFIG,
                step=step,
                trace_rows=trace_rows,
                mc_id=mc_id,
                record_trace=(mc_id < TRACE_MC_LIMIT and len(trace_rows) < MAX_TRACE_ROWS)
            )

            executor.run_one_time_step(state, ctx)

            # accumulate this step payments
            future_paid += state["payment_k"].values

        reserves[mc_id, :] = future_paid
        portfolio_reserve[mc_id] = float(np.sum(future_paid))

    # ------------------------------------------------------------
    # Chain Ladder benchmark (from training_data)
    # ------------------------------------------------------------
    incr_triangle = _build_incremental_triangle_with_nan(training_df, valuation_year)
    cl_result = _chain_ladder(incr_triangle, valuation_year)

    # ------------------------------------------------------------
    # Actual benchmark (from full_data sheet), optional
    # Store both:
    # - actual_all: includes claims that appear only after valuation
    # - actual_restricted: only claim_ids present in snapshot/training
    # ------------------------------------------------------------
    actual_all = None
    actual_restricted = None
    try:
        full_df = pd.read_excel(INPUT_FILE, sheet_name=FULL_SHEET, engine="openpyxl")
        full_df = ensure_columns(full_df)

        # compute actual for all claims
        actual_all = _compute_actual(full_df, valuation_year, allowed_claim_ids=None)

        # compute actual restricted to claims in snapshot
        allowed = set(map(int, claim_ids.tolist()))
        actual_restricted = _compute_actual(full_df, valuation_year, allowed_claim_ids=allowed)
    except Exception:
        actual_all = None
        actual_restricted = None

    # ------------------------------------------------------------
    # Save raw output
    # ------------------------------------------------------------
    hirem_raw = {
        "claim_ids": claim_ids,
        "paid_to_date": paid_to_date,
        "future_paid_mc": reserves,
        "portfolio_mc": portfolio_reserve,
        "trace_long": pd.DataFrame(trace_rows),
    }

    raw_output = {
        "hirem": hirem_raw,
        "chain_ladder": cl_result,
        "actual": {
            "all": actual_all,
            "restricted": actual_restricted,
        },
        "meta": {
            "valuation_year": valuation_year,
            "N_SIM": N_SIM,
            "HORIZON": HORIZON,
            "timestamp": datetime.now().isoformat(),
            "process_steps": ordered_step_names,
            "trace_mc_limit": TRACE_MC_LIMIT,
            "train_sheet": TRAIN_SHEET,
            "full_sheet": FULL_SHEET,
        }
    }

    with open(RAW_FILE, "wb") as f:
        pickle.dump(raw_output, f)

    print("✅ HIREM raw simulation output saved:", RAW_FILE)
    print(f"ℹ️ valuation_year inferred from training_data: {valuation_year}")
    print(f"ℹ️ steps order used: {ordered_step_names}")


if __name__ == "__main__":
    main()
# Multi-step Monte Carlo RBNS simulation
# HIREM-only (Model 1/2/3 as ordered layers)
#
# Backtest-ready:
# - valuation_year = max(calendar_year) in training_data (no hardcode)
# - snapshot = rows with calendar_year == valuation_year
