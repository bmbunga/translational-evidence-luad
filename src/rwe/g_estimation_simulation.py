from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
import logging


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

SEED = 42
N = 3000


def simulate_data(n=N, seed=SEED):
    rng = np.random.default_rng(seed)

    # confounders
    age = rng.normal(65, 10, n)
    severity = rng.normal(0, 1, n)

    # treatment depends on severity
    lp_treat = -0.5 + 0.9 * severity + 0.02 * (age - 65)
    p_treat = 1 / (1 + np.exp(-lp_treat))
    treatment = rng.binomial(1, p_treat, n)

    # true treatment effect
    psi_true = -2.0

    # outcome (continuous)
    y = (
        10
        + 2.5 * severity
        + 0.3 * (age - 65)
        + psi_true * treatment
        + rng.normal(0, 1, n)
    )

    df = pd.DataFrame({
        "age": age,
        "severity": severity,
        "treatment": treatment,
        "y": y,
    })

    return df, psi_true


def g_estimation(df):
    """
    Find psi such that residual outcome is independent of treatment
    """

    def estimate_coef(psi):
        # "remove" treatment effect
        y_star = df["y"] - psi * df["treatment"]

        X = sm.add_constant(df[["treatment", "age", "severity"]])
        model = sm.OLS(y_star, X).fit()

        # coefficient of treatment should be ~0
        return model.params["treatment"]

    # grid search for psi
    psi_grid = np.linspace(-4, 1, 200)

    coefs = []
    for psi in psi_grid:
        coef = estimate_coef(psi)
        coefs.append(coef)

    coefs = np.array(coefs)

    # find psi where coef ≈ 0
    idx = np.argmin(np.abs(coefs))
    psi_hat = psi_grid[idx]

    return psi_hat, psi_grid, coefs


def naive_model(df):
    X = sm.add_constant(df[["treatment", "age", "severity"]])
    model = sm.OLS(df["y"], X).fit()
    return model.params["treatment"]


def main():
    df, psi_true = simulate_data()

    psi_naive = naive_model(df)
    psi_hat, grid, coefs = g_estimation(df)

    print("\n=== TRUE EFFECT ===")
    print(f"psi_true = {psi_true:.3f}")

    print("\n=== NAIVE REGRESSION ===")
    print(f"psi_naive = {psi_naive:.3f}")

    print("\n=== G-ESTIMATION ===")
    print(f"psi_hat = {psi_hat:.3f}")

    print("\n=== DIAGNOSTIC ===")
    print(f"Residual treatment association ≈ {coefs[np.argmin(np.abs(coefs))]:.4f}")


if __name__ == "__main__":
    main()