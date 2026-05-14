
# src/engine/simulation_utils.py
import numpy as np


def severity_mean(model_obj, X_df, config, kind="payment"):
    """
    Mean severity with numerical guardrails.
    """
    guards = config.get("severity_guards", {})
    log_min = float(guards.get("log_mu_min", -20.0))

    if kind == "incurred":
        log_max = float(guards.get("log_mu_max_incurred", np.log(1e7)))
    else:
        log_max = float(guards.get("log_mu_max_payment", np.log(1e7)))

    if model_obj is None:
        return np.zeros(len(X_df), dtype=float)

    if isinstance(model_obj, dict) and "base" in model_obj and "sigma2" in model_obj:
        base = model_obj["base"]
        sigma2 = float(model_obj["sigma2"])
        log_mu = base.predict(X_df) + 0.5 * sigma2
    else:
        log_mu = model_obj.predict(X_df)

    log_mu = np.clip(np.asarray(log_mu, dtype=float), log_min, log_max)

    mu = np.exp(log_mu)
    mu = np.where(np.isfinite(mu), mu, np.exp(log_max))
    mu = np.maximum(mu, 0.0)
    return mu


def draw_lognormal_from_mean(mu, cv, rng):
    mu = np.asarray(mu, dtype=float)
    mu = np.where(np.isfinite(mu), mu, 1e-6)
    mu = np.maximum(mu, 1e-6)

    sigma2 = np.log(1.0 + float(cv) ** 2)

    return rng.lognormal(
        mean=np.log(mu) - 0.5 * sigma2,
        sigma=np.sqrt(sigma2),
        size=len(mu)
    )
