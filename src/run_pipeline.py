
# src/run_pipeline.py
# ============================================================
# Main HIREM pipeline runner
# - trains Model 1-3 (if enabled)
# - runs one-step prediction
# - runs full reserve simulation
# - builds management Excel
# ============================================================

from src.config import PIPELINE_CONFIG, RUN_MODE

from src import (
    train_model1,
    train_model2,
    train_model3,
    predict,
    simulate_reserve,
)


from src.outputs.build_management_view import main as build_management_view



def main():
    print("▶️ Individual Claim Reserving pipeline started (HIREM-only)")
    print(f"🔧 Run mode: {RUN_MODE}")

    if PIPELINE_CONFIG.get("train_models", True):
        print("🔧 Training models (HIREM Model 1-3)...")
        train_model1.main()
        train_model2.main()
        train_model3.main()
        print("✅ Models trained")

    if RUN_MODE in ("one_step", "both"):
        print("➡️ Running ONE-STEP prediction (k → k+1)")
        predict.main()
        print("✅ One-step prediction finished")

    if RUN_MODE in ("full_reserve", "both"):
        print("➡️ Running FULL RESERVE simulation (multi-step MC)")
        simulate_reserve.main()
        print("✅ Full reserve simulation finished")

    print("📊 Building management / presentation Excel")
    build_management_view()
    print("✅ Pipeline finished successfully")


if __name__ == "__main__":
    main()
