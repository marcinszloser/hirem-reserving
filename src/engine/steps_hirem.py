
# src/engine/steps_hirem.py
import numpy as np
import pandas as pd

from src.engine.step_base import Step
from src.engine.simulation_utils import severity_mean, draw_lognormal_from_mean
from src.feature_builder import build_X


def draw_gamma_from_mean(mu, cv, rng):
    mu = np.asarray(mu, dtype=float)
    mu = np.where(np.isfinite(mu), mu, 1e-6)
    mu = np.maximum(mu, 1e-6)
    cv = float(cv)
    shape = 1.0 / (cv ** 2)
    scale = mu / shape
    return rng.gamma(shape=shape, scale=scale, size=len(mu))


class OpenOnly(Step):
    def mask(self, state, ctx):
        return (~state["closed"]).astype(bool)


# ---------------------------------------------------------
# advance time (should run FIRST in each step)
# ---------------------------------------------------------
class StepAdvance(OpenOnly):
    name = "advance_time"

    def run(self, state, ctx):
        m = self.mask(state, ctx)
        state.loc[m, "dev_age"] = state.loc[m, "dev_age"] + 1
        state.loc[m, "dev_period"] = state.loc[m, "dev_period"] + 1


# ---------------------------------------------------------
# Model 1: settlement / close
# ---------------------------------------------------------

class StepModel1(OpenOnly):
    name = "model1"

    def run(self, state, ctx):
        m = self.mask(state, ctx)
        df = state.loc[m].copy()

        pack = ctx.models["model1"]
        model = pack["model"]
        feats = pack["features"]
        cols = pack.get("x_columns")

        X = build_X(df, feats, "hirem model1 settlement")
        if cols is not None:
            X = X.reindex(columns=cols, fill_value=0)

        p_close = model.predict_proba(X)[:, 1]
        close = ctx.rng.uniform(size=len(p_close)) < p_close

        # ✅ zapis probabilistyki i draw
        state.loc[df.index, "p_close"] = p_close
        state.loc[df.index, "draw_close"] = close

        # ✅ KLUCZOWE: settlement w tym kroku jako feature
        state.loc[df.index, "settlement"] = close.astype(int)

        # ✅ NIE zamykamy jeszcze szkody
        state.loc[df.index, "to_be_closed"] = close.astype(bool)



# ---------------------------------------------------------
# Model 2: payment indicator
# ---------------------------------------------------------

class StepModel2(OpenOnly):
    name = "model2"

    def run(self, state, ctx):
        m = self.mask(state, ctx)
        df = state.loc[m].copy()

        pack = ctx.models["model2"]
        model = pack["model"]
        feats = pack["features"]
        cols = pack.get("x_columns")

        X = build_X(df, feats, "hirem model2 payment")
        if cols is not None:
            X = X.reindex(columns=cols, fill_value=0)

        p_pay = model.predict_proba(X)[:, 1]
        pay = ctx.rng.uniform(size=len(p_pay)) < p_pay

        state.loc[df.index, "p_pay"] = p_pay
        state.loc[df.index, "draw_payment_ind"] = pay.astype(int)



# ---------------------------------------------------------
# Model 3: size (only if payment == 1)
# ---------------------------------------------------------
class StepModel3(OpenOnly):
    name = "model3"

    def run(self, state, ctx):
        m = self.mask(state, ctx)
        df = state.loc[m].copy()

        pay_ind = df.get("draw_payment_ind", 0)
        pay_ind = pd.to_numeric(pay_ind, errors="coerce").fillna(0).astype(int).values
        mask_pay = pay_ind == 1

        payment_k = np.zeros(len(df), dtype=float)

        if mask_pay.any():
            df_pay = df.loc[mask_pay].copy()

            pack = ctx.models["model3"]
            model = pack["model"]
            feats = pack["features"]
            cols = pack.get("x_columns")

            X = build_X(df_pay, feats, "hirem model3 size")
            if cols is not None:
                X = X.reindex(columns=cols, fill_value=0)

            mu = severity_mean(model, X, ctx.config, kind="payment")

            dist = ctx.config.get("size_distribution", "gamma").lower()
            cv = float(ctx.config.get("cv_size", 1.0))

            if dist == "lognormal":
                amt = draw_lognormal_from_mean(mu, cv, ctx.rng)
            else:
                amt = draw_gamma_from_mean(mu, cv, ctx.rng)

            payment_k[mask_pay] = amt

        state.loc[df.index, "payment_k"] = payment_k
        state.loc[df.index, "draw_payment"] = payment_k
        state.loc[df.index, "cum_paid"] = state.loc[df.index, "cum_paid"].values + payment_k

        state.loc[df.index, "case_reserve"] = np.maximum(
            0.0,
            state.loc[df.index, "incurred"].values - state.loc[df.index, "cum_paid"].values
        )
        state.loc[df.index, "open_k"] = (state.loc[df.index, "case_reserve"] > 0).astype(int)




class StepFinalizeClose(Step):
    name = "finalize_close"

    def run(self, state, ctx):
        mask = state.get("to_be_closed", False)

        idx = state.index[mask]

        # ✅ teraz faktycznie zamykamy
        state.loc[idx, "closed"] = True

        # finalize financials
        state.loc[idx, "incurred"] = state.loc[idx, "cum_paid"]
        state.loc[idx, "case_reserve"] = 0.0
        state.loc[idx, "open_k"] = 0

        # reset flag
        state.loc[idx, "to_be_closed"] = False






# ---------------------------------------------------------
# trace
# ---------------------------------------------------------

class StepTrace(Step):
    name = "trace"

    def run(self, state, ctx):
        if ctx.trace_rows is None:
            return
        if hasattr(ctx, "record_trace") and not ctx.record_trace:
            return

        for _, r in state.iterrows():
            draws = []

            # zawsze pokaż model1 draw (jeśli jest)
            if "draw_close" in r:
                draws.append(
                    f"model1:settlement~bern(p={float(r.get('p_close', np.nan)):.4f}) -> {bool(r.get('draw_close'))}"
                )

            # zawsze pokaż model2 draw (jeśli jest)
            if "draw_payment_ind" in r:
                p_pay = r.get("p_pay", np.nan)
                draw_ind = r.get("draw_payment_ind", np.nan)
                if pd.notna(draw_ind):
                    draws.append(f"model2:payment~bern(p={float(p_pay):.4f}) -> {int(draw_ind)}")
                else:
                    draws.append("model2:payment~skipped (no draw)")

            # zawsze pokaż model3 kwotę (jeśli >0)
            if pd.notna(r.get("draw_payment", np.nan)) and float(r.get("draw_payment", 0.0)) != 0.0:
                draws.append(
                    f"model3:size~{ctx.config.get('size_distribution','gamma')} -> {float(r.get('draw_payment')):.2f}"
                )

            # pokaż status zamknięcia NA KOŃCU (żeby było jasne, że to stan po kroku)
            if bool(r.get("to_be_closed", False)):
                draws.append("claim_will_close_this_step")
            if bool(r.get("closed", False)):
                draws.append("claim_closed(end_of_step)")

            ctx.trace_rows.append({
                "mc_id": getattr(ctx, "mc_id", None),
                "step": ctx.step,
                "claim_id": int(r["claim_id"]),
                "dev_period": int(r.get("dev_period", -1)),
                "cum_paid": float(r.get("cum_paid", 0.0)),
                "incurred": float(r.get("incurred", 0.0)),
                "case_reserve": float(r.get("case_reserve", 0.0)),
                "closed": bool(r.get("closed", False)),
                "random_draws": " | ".join(draws),
            })


REGISTRY = {
    "advance_time": StepAdvance(),
    "model1": StepModel1(),
    "model2": StepModel2(),
    "model3": StepModel3(),
    "finalize_close": StepFinalizeClose(),  # ✅ NOWE
    "trace": StepTrace(),
}
