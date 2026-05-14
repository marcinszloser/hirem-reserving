
# src/reserving/snapshot.py

def split_by_valuation_year(training_data, full_data):
    """
    Derive valuation year from training data and split full data.
    """
    valuation_year = training_data["calendar_year"].max()

    snapshot = training_data[
        training_data["calendar_year"] == valuation_year
    ].copy()

    actual = full_data[
        full_data["calendar_year"] > valuation_year
    ].copy()

    return valuation_year, snapshot, actual
