
# src/reserving/actual.py

def compute_actual(actual_data):
    return {
        "portfolio": actual_data["size"].sum(),
        "triangle": (
            actual_data
            .groupby(["reporting_year", "development_year"])["size"]
            .sum()
            .unstack(fill_value=0)
            .sort_index()
        )
    }
