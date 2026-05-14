
import pandas as pd
import numpy as np
from pathlib import Path


# ============================================================
# INPUT (R output, long format)
# ============================================================

INPUT_FILE = r"C:\Users\Marcin.Szloser\OneDrive - EY\Desktop\Individual Claim Reserving\data\arch\reserving_data_all.xlsx"

# If the file has multiple sheets, change this:
INPUT_SHEET = 0   # or sheet name, e.g. "reserving_data_all"

# ============================================================
# OUTPUT (for Python HIREM pipeline)
# ============================================================

OUTPUT_FILE = r"C:\Users\Marcin.Szloser\OneDrive - EY\Desktop\Individual Claim Reserving\data\arch\hirem_input.xlsx"


# ============================================================
# BUILD TRAINING DATA
# ============================================================

def build_training_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Builds HIREM-compatible training_data from reserving_data_all (R).
    One row = claim_id x development year
    """

    df = df.copy()

    # --------------------------------------------------------
    # Mandatory identifiers (align with Python pipeline)
    # --------------------------------------------------------
    df = df.rename(columns={
        "claim.nr": "claim_id",
        "development_year": "dev_period",
        "dev.year.fact": "dev.year.fact",
        "calendar.year": "calendar.year",
    })

    df["claim_id"] = df["claim_id"].astype(int)
    df["dev_period"] = df["dev_period"].astype(int)
    df["development_year"] = df["dev_period"]

    # --------------------------------------------------------
    # HIREM state variables
    # --------------------------------------------------------
    # payment indicator
    df["payment"] = (df["size"] > 0).astype(int)

    # settlement indicator (already 0/1 in R)
    df["settlement"] = df["settlement"].astype(int)

    # open indicator
    df["open_k"] = df["open"].astype(int)

    # --------------------------------------------------------
    # Calendar & timing
    # --------------------------------------------------------
    df["rep.month"] = df["rep.month"].astype(int)
    df["rep.delay"] = df["rep.delay"].astype(float)
    df["reporting_year"] = df["reporting_year"].astype(int)

    # --------------------------------------------------------
    # Financials
    # --------------------------------------------------------
    df["size"] = df["size"].astype(float)

    # cumulative paid (needed by simulator / trace)
    df = df.sort_values(["claim_id", "dev_period"])
    df["cum_paid"] = df.groupby("claim_id")["size"].cumsum()

    # --------------------------------------------------------
    # Final column selection (explicit & minimal)
    # --------------------------------------------------------
    training_cols = [
        "claim_id",
        "dev_period",
        "development_year",
        "dev.year.fact",
        "calendar.year",

        "X1",
        "X2",
        "rep.delay",
        "reporting_year",
        "rep.month",

        "open_k",
        "settlement",
        "payment",
        "size",
        "cum_paid",
    ]

    training_data = df[training_cols].copy()

    return training_data


# ============================================================
# BUILD FEATURE SETS (from R formulas)
# ============================================================



def build_feature_sets() -> pd.DataFrame:
    """
    Feature sets mirroring R HIREM formulas:

    settlement ~ as.factor(X1) + dev.year.fact
    payment    ~ settlement + as.factor(X1) + dev.year.fact * rep.month
    size       ~ settlement + as.factor(X1) + dev.year.fact * rep.month
                 + X2 + rep.delay + factor(reporting_year)
    """

    feature_sets = pd.DataFrame({
        "model": [
            # Model 1 – settlement (2)
            "model1", "model1",

            # Model 2 – payment (4)
            "model2", "model2", "model2", "model2",

            # Model 3 – size (7)
            "model3", "model3", "model3",
            "model3", "model3", "model3", "model3",
        ],
        "feature": [
            # -------- Model 1
            "C(X1)",
            "dev.year.fact",

            # -------- Model 2
            "settlement",
            "C(X1)",
            "dev.year.fact",
            "rep.month",

            # -------- Model 3
            "settlement",
            "C(X1)",
            "dev.year.fact",
            "rep.month",
            "X2",
            "rep.delay",
            "C(reporting_year)",
        ]
    })

    return feature_sets



# ============================================================
# MAIN
# ============================================================

def main():
    print("▶️ Reading R output:", INPUT_FILE)

    df_r = pd.read_excel(INPUT_FILE, sheet_name=INPUT_SHEET)

    print("✅ Rows loaded:", len(df_r))

    print("▶️ Building training_data...")
    training_data = build_training_data(df_r)

    print("▶️ Building feature_sets...")
    feature_sets = build_feature_sets()

    out_path = Path(OUTPUT_FILE)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("▶️ Writing XLSX:", OUTPUT_FILE)
    with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
        training_data.to_excel(writer, sheet_name="training_data", index=False)
        feature_sets.to_excel(writer, sheet_name="feature_sets", index=False)

    print("✅ HIREM input file created successfully:")
    print("   - sheet: training_data")
    print("   - sheet: feature_sets")
    print("📄", OUTPUT_FILE)


if __name__ == "__main__":
    main()
