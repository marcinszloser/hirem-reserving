
from pathlib import Path
from openpyxl import load_workbook
from openpyxl.utils import get_column_letter

# ============================================================
# ABSOLUTE PATH – CHANGE ONLY IF YOU MOVE THE PROJECT
# ============================================================

PROJECT_ROOT = Path(r"C:\Users\Marcin.Szloser\OneDrive - EY\Desktop\Individual Claim Reserving")
INPUT_XLSX = PROJECT_ROOT / "data" / "input_claims.xlsx"
SHEET_NAME = "feature_sets"

# ============================================================
# FEATURE SETS – WORKING BASELINE + MODEL 2
# ============================================================

ROWS = [
    ["model", "kind", "value"],

    # ---------------- model1 ----------------
    ["model1", "X", "cum_paid"],
    ["model1", "X", "incurred"],
    ["model1", "X", "case_reserve"],
    ["model1", "X", "payment_prev"],
    ["model1", "X", "incurred_change_prev"],
    ["model1", "X", "dev_age"],
    ["model1", "X", "segment"],
    ["model1", "X", "claim_type_body"],
    ["model1", "y", "Y"],

    # ---------------- model2 (NEW) ----------------
    ["model2", "condition", "incremental_payment != 0"],
    ["model2", "X", "cum_paid"],
    ["model2", "X", "incurred"],
    ["model2", "X", "case_reserve"],
    ["model2", "X", "dev_age"],
    ["model2", "X", "segment"],
    ["model2", "X", "claim_type_body"],
    ["model2", "y", "payment_sign"],

    # ---------------- model3 ----------------
    ["model3", "condition", "incremental_payment > 0"],
    ["model3", "X", "cum_paid"],
    ["model3", "X", "incurred"],
    ["model3", "X", "case_reserve"],
    ["model3", "X", "dev_age"],
    ["model3", "X", "segment"],
    ["model3", "X", "claim_type_body"],
    ["model3", "y", "incremental_payment"],

    # ---------------- model4 ----------------
    ["model4", "X", "cum_paid"],
    ["model4", "X", "incurred"],
    ["model4", "X", "case_reserve"],
    ["model4", "X", "incremental_payment"],
    ["model4", "X", "payment_prev"],
    ["model4", "X", "incurred_change_prev"],
    ["model4", "X", "dev_age"],
    ["model4", "X", "segment"],
    ["model4", "X", "claim_type_body"],
    ["model4", "y", "close_event"],

    # ---------------- model5 ----------------
    ["model5", "condition", "incurred_changed_k == 1 & open_k == 1"],
    ["model5", "X", "cum_paid_prev"],
    ["model5", "X", "incurred_prev"],
    ["model5", "X", "case_reserve_prev"],
    ["model5", "X", "incremental_payment"],
    ["model5", "X", "payment_prev"],
    ["model5", "X", "incurred_change_prev"],
    ["model5", "X", "dev_age"],
    ["model5", "X", "segment"],
    ["model5", "X", "claim_type_body"],
    ["model5", "y", "incurred"],
]

# ============================================================
# WRITE SHEET
# ============================================================

def autosize(ws):
    for col in range(1, ws.max_column + 1):
        max_len = max(
            (len(str(ws.cell(row=r, column=col).value))
             for r in range(1, ws.max_row + 1)
             if ws.cell(row=r, column=col).value),
            default=10
        )
        ws.column_dimensions[get_column_letter(col)].width = min(max_len + 2, 60)


def main():
    print(">>> WRITING TO FILE:")
    print(">>>", INPUT_XLSX.resolve())

    if not INPUT_XLSX.exists():
        raise FileNotFoundError(f"File does not exist: {INPUT_XLSX}")

    wb = load_workbook(INPUT_XLSX)

    if SHEET_NAME in wb.sheetnames:
        del wb[SHEET_NAME]

    ws = wb.create_sheet(SHEET_NAME)
    for row in ROWS:
        ws.append(row)

    autosize(ws)
    wb.save(INPUT_XLSX)

    print("✅ feature_sets written successfully")
    print("✅ models included:", sorted(set(r[0] for r in ROWS[1:])))


if __name__ == "__main__":
    main()
