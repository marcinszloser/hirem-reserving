
import pandas as pd
from src.config import INPUT_FILE, TRAIN_SHEET, FEATURE_SET_SHEET
from src.data_prep import ensure_columns
from src.feature_sets import load_feature_sets
from src.feature_builder import build_X

df = pd.read_excel(INPUT_FILE, sheet_name=TRAIN_SHEET, engine="openpyxl")
df = ensure_columns(df)

specs = load_feature_sets(INPUT_FILE, FEATURE_SET_SHEET)

for model_name in ["model1","model2","model3"]:
    spec = specs[model_name]
    df_fit = df.query(spec["condition"], engine="python").copy() if spec["condition"] else df.copy()
    X = build_X(df_fit, spec["X"], f"check {model_name}")
    print(model_name, "X rows:", len(X), "y rows:", len(df_fit[spec["y"]]))
