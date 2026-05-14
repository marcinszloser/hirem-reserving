
import numpy as np
# src/config.py
# ============================================================
# Central configuration (HIREM-only)
# ============================================================

INPUT_FILE = "data/input_claims.xlsx"
FEATURE_SET_SHEET = "feature_sets"
TRAIN_SHEET = "training_data"

OUTPUT_DIR = "output"

# ============================================================
# HIREM model artifacts (ordered layers)
# ============================================================
MODEL1_FILE = "output/model1_settlement.pkl"   # Model 1: settlement/close
MODEL2_FILE = "output/model2_payment.pkl"      # Model 2: payment indicator
MODEL3_FILE = "output/model3_size.pkl"         # Model 3: size (Gamma/log)

# One-step output
PREDICT_OUT_FILE = "output/predictions_mc.xlsx"

# IDs
ID_COLS = ["claim_id", "dev_period"]

# Seed
RANDOM_SEED = 42

# ============================================================
# Pipeline orchestration
# ============================================================
RUN_MODE = "both"  # "one_step", "full_reserve", "both"

PIPELINE_CONFIG = {
    "train_models": True,
}

# ============================================================
# One-step demo config (predict.py)
# ============================================================
PREDICT_CONFIG = {
    "sheet_simulation": "simulation_k_plus_1",
    "sheet_trace": "trace_per_claim",
    "sheet_metadata": "metadata",
}



# -------------------------------
# Benchmarks to compute
# -------------------------------
RESERVING_BENCHMARKS = {
    "hirem": True,
    "chain_ladder": True,
    "actual": True,   # only meaningful in backtests
}


# ============================================================
# Full reserve simulation config (simulate_reserve.py + management view)
# ============================================================
SIM_RESERVE_CONFIG = {
    # MC controls
    "n_sim": 1000,
    "horizon": 20,

    # HIREM-only process
    "process_mode": "hirem",

    # Steps = layers (ordered)
    "process_steps_one_step": [
        "model1",
        "model2",
        "model3",
        "finalize_close",
        "trace",
        "advance_time",
    ],
    "process_steps": [
        "model1",
        "model2",
        "model3",
        "finalize_close",
        "trace",
        "advance_time",
    ],

    # size distribution (HIREM-like: Gamma(link=log))
    "size_distribution": "gamma",   # "gamma" or "lognormal"
    "cv_size": 1.0,

    # quantiles for portfolio reserve reporting
    "quantiles": [0.50, 0.75, 0.90, 0.95, 0.995],

    # raw simulation output
    "raw_output_file": "output/simulation_raw.pkl",

    # management / board output
    "out_file": "output/reserve_simulation.xlsx",
    "sheet_management": "management_summary",
    "sheet_portfolio": "reserve_summary",
    "sheet_claim": "claim_reserve_summary",
    "sheet_comparison": "reserve_comparison",
    "sheet_top_drivers": "top_drivers",
    "sheet_bridge": "portfolio_bridge",
    "sheet_trace_long": "trace_long",
    "include_trace_long": True,

    # safety
    "max_trace_rows": 250000,
    "trace_mc_limit": 10,   # trace only for first N MC paths

    # guardrails for mean prediction -> draw (numerical stability)
    "severity_guards": {
        "log_mu_min": -20.0,
        "log_mu_max_payment": np.log(25_000_000),     # 25 mln
        "log_mu_max_incurred": np.log(100_000_000),   # unused in HIREM-only (kept for stability)
    },
}
