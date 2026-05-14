
# src/predict.py
import os
import numpy as np
import pandas as pd
import joblib
from datetime import datetime

from src.config import (
    INPUT_FILE, TRAIN_SHEET, PREDICT_OUT_FILE, OUTPUT_DIR, RANDOM_SEED,
    MODEL1_FILE, MODEL2_FILE, MODEL3_FILE, ID_COLS,
    SIM_RESERVE_CONFIG, PREDICT_CONFIG
)
from src.data_prep import ensure_columns, last_snapshot

from src.engine.executor import PipelineExecutor
from src.engine.steps_hirem import REGISTRY
from src.engine.step_base import StepContext


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    rng = np.random.default_rng(RANDOM_SEED)

    df = pd.read_excel(INPUT_FILE, sheet_name=TRAIN_SHEET, engine="openpyxl")
    df = ensure_columns(df)
    state = last_snapshot(df).copy()

    # init required state columns
    if "closed" not in state.columns:
        state["closed"] = False
    state["payment_k"] = 0.0
    if "open_k" not in state.columns:
        state["open_k"] = 1

    # load models
    p1 = joblib.load(MODEL1_FILE)
    p2 = joblib.load(MODEL2_FILE)
    p3 = joblib.load(MODEL3_FILE)



    models = {
        "model1": {
            "model": p1["model"],
            "features": p1["features_used"],
            "x_columns": p1.get("x_columns"),
        },
        "model2": {
            "model": p2["model"],
            "features": p2["features_used"],
            "x_columns": p2.get("x_columns"),
        },
        "model3": {
            "model": p3["model"],
            "features": p3["features_used"],
            "x_columns": p3.get("x_columns"),
        },
}





    step_names = SIM_RESERVE_CONFIG["process_steps_one_step"]

    # ✅ FIX: wymuś poprawną kolejność (k -> k+1)
    ordered_step_names = []

    # advance_time zawsze pierwsze
    if "advance_time" in step_names:
        ordered_step_names.append("advance_time")

    # reszta oprócz trace
    for name in step_names:
        if name not in ["advance_time", "trace"]:
            ordered_step_names.append(name)

    # trace zawsze na końcu
    if "trace" in step_names:
        ordered_step_names.append("trace")

    steps = [REGISTRY[name] for name in ordered_step_names]
    executor = PipelineExecutor(steps)


    ctx = StepContext(
        rng=rng,
        models=models,
        config=SIM_RESERVE_CONFIG,
        step=1,
        trace_rows=[],
        mc_id=None,
        record_trace=True
    )

    executor.run_one_time_step(state, ctx)

    # output
    result = state[ID_COLS + ["cum_paid", "incurred", "case_reserve"]].copy()
    result = result.rename(columns={
        "cum_paid": "cum_paid_next",
        "incurred": "incurred_next",
        "case_reserve": "case_reserve_next",
    })

    trace_df = pd.DataFrame(ctx.trace_rows)

    meta = pd.DataFrame({
        "key": ["run_timestamp", "mode", "process_steps"],
        "value": [
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "HIREM one-step WITH TRACE",
            str(ordered_step_names),
        ]
    })

    with pd.ExcelWriter(PREDICT_OUT_FILE, engine="openpyxl") as writer:
        result.to_excel(writer, index=False, sheet_name=PREDICT_CONFIG["sheet_simulation"])
        trace_df.to_excel(writer, index=False, sheet_name=PREDICT_CONFIG["sheet_trace"])
        meta.to_excel(writer, index=False, sheet_name=PREDICT_CONFIG["sheet_metadata"])

    print("✅ Prediction with trace saved:", PREDICT_OUT_FILE)


if __name__ == "__main__":
    main()
