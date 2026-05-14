
# src/reserving/chain_ladder.py

import numpy as np
import pandas as pd


def build_incremental_triangle(data):
    return (
        data
        .groupby(["reporting_year", "development_year"])["size"]
        .sum()
        .unstack(fill_value=0)
        .sort_index()
    )


def chain_ladder(incr):
    cum = incr.cumsum(axis=1)

    factors = []
    for j in range(cum.shape[1] - 1):
        num = cum.iloc[:-j-1, j+1].sum()
        den = cum.iloc[:-j-1, j].sum()
        factors.append(num / den)

    factors = np.array(factors)

    proj = cum.copy()
    for j, f in enumerate(factors):
        col_next = proj.columns[j+1]
        col_prev = proj.columns[j]
        mask = proj[col_next] == 0
        proj.loc[mask, col_next] = proj.loc[mask, col_prev] * f

    ultimate = proj.iloc[:, -1]
    paid = cum.apply(
        lambda r: r[r > 0].iloc[-1] if (r > 0).any() else 0, axis=1
    )

    reserve = ultimate - paid

    return {
        "incremental_triangle": incr,
        "cumulative_triangle": cum,
        "projected_triangle": proj,
        "development_factors": pd.DataFrame({
            "development_step": range(1, len(factors) + 1),
            "factor": factors,
        }),
        "reserve_by_ay": reserve,
        "portfolio_reserve": reserve.sum(),
    }
