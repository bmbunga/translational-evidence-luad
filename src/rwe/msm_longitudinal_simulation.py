from __future__ import annotations

import logging
import numpy as np
import pandas as pd
import statsmodels.api as sm


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

SEED = 42
N = 5000


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def simulate_longitudinal_data(n: int = N, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # baseline
    age = rng.normal(65, 10, n)
    l0 = rng.normal(0, 1, n)

    # treatment at t0 depends on baseline severity
    p_a0 = sigmoid(-0.4 + 0.8 * l0 + 0.02 * (age - 65))
    a0 = rng.binomial(1, p_a0, n)

    # time-varying confounder at t1 affected by prior treatment
    l1 = 0.8 * l0 - 0.9 * a0 + rng.normal(0, 1, n)

    # treatment at t1 depends on updated severity
    p_a1 = sigmoid(-0.3 + 0.9 * l1 + 0.02 * (age - 65))
    a1 = rng.binomial(1, p_a1, n)

    # time-varying confounder at t2 affected by prior treatment history
    l2 = 0.7 * l1 - 0.8 * a1 + rng.normal(0, 1, n)

    # treatment at t2 depends on current confounder
    p_a2 = sigmoid(-0.2 + 0.9 * l2 + 0.02 * (age - 65))
    a2 = rng.binomial(1, p_a2, n)

    # final outcome
    # treatment history is protective, severity history is harmful
    lp_y = (
        -2.2
        + 0.03 * (age - 65)
        + 0.6 * l0
        + 0.7 * l1
        + 0.8 * l2
        - 0.7 * a0
        - 0.8 * a1
        - 0.9 * a2
    )
    p_y = sigmoid(lp_y)
    y = rng.binomial(1, p_y, n)

    df = pd.DataFrame({
        "age": age,
        "l0": l0,
        "a0": a0,
        "l1": l1,
        "a1": a1,
        "l2": l2,
        "a2": a2,
        "y": y,
    })

    df["cum_treatment"] = df["a0"] + df["a1"] + df["a2"]
    return df


def naive_regression(df: pd.DataFrame) -> pd.DataFrame:
    """
    Naive model adjusts for time-varying covariates directly.
    This can bias the total treatment effect.
    """
    X = sm.add_constant(df[["cum_treatment", "age", "l0", "l1", "l2"]].astype(float), has_constant="add")
    y = df["y"].astype(float)

    model = sm.Logit(y, X).fit(disp=False)

    out = pd.DataFrame({
        "term": model.params.index,
        "coef": model.params.values,
        "odds_ratio": np.exp(model.params.values),
        "p_value": model.pvalues.values,
    })
    return out


def estimate_stabilized_weights(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    # --- t0 ---
    # denominator: P(A0 | age, l0)
    X0_d = sm.add_constant(out[["age", "l0"]].astype(float), has_constant="add")
    m0_d = sm.Logit(out["a0"].astype(float), X0_d).fit(disp=False)
    p0_d = m0_d.predict(X0_d)

    # numerator: P(A0 | age)
    X0_n = sm.add_constant(out[["age"]].astype(float), has_constant="add")
    m0_n = sm.Logit(out["a0"].astype(float), X0_n).fit(disp=False)
    p0_n = m0_n.predict(X0_n)

    sw0 = np.where(out["a0"] == 1, p0_n / p0_d, (1 - p0_n) / (1 - p0_d))

    # --- t1 ---
    # denominator: P(A1 | age, a0, l0, l1)
    X1_d = sm.add_constant(out[["age", "a0", "l0", "l1"]].astype(float), has_constant="add")
    m1_d = sm.Logit(out["a1"].astype(float), X1_d).fit(disp=False)
    p1_d = m1_d.predict(X1_d)

    # numerator: P(A1 | age, a0)
    X1_n = sm.add_constant(out[["age", "a0"]].astype(float), has_constant="add")
    m1_n = sm.Logit(out["a1"].astype(float), X1_n).fit(disp=False)
    p1_n = m1_n.predict(X1_n)

    sw1 = np.where(out["a1"] == 1, p1_n / p1_d, (1 - p1_n) / (1 - p1_d))

    # --- t2 ---
    # denominator: P(A2 | age, a0, a1, l0, l1, l2)
    X2_d = sm.add_constant(out[["age", "a0", "a1", "l0", "l1", "l2"]].astype(float), has_constant="add")
    m2_d = sm.Logit(out["a2"].astype(float), X2_d).fit(disp=False)
    p2_d = m2_d.predict(X2_d)

    # numerator: P(A2 | age, a0, a1)
    X2_n = sm.add_constant(out[["age", "a0", "a1"]].astype(float), has_constant="add")
    m2_n = sm.Logit(out["a2"].astype(float), X2_n).fit(disp=False)
    p2_n = m2_n.predict(X2_n)

    sw2 = np.where(out["a2"] == 1, p2_n / p2_d, (1 - p2_n) / (1 - p2_d))

    out["sw"] = sw0 * sw1 * sw2

    # truncate
    lo = out["sw"].quantile(0.01)
    hi = out["sw"].quantile(0.99)
    out["sw_trunc"] = out["sw"].clip(lo, hi)

    return out


def msm_regression(df: pd.DataFrame, weight_col: str = "sw_trunc") -> pd.DataFrame:
    """
    MSM final model:
    outcome ~ cumulative treatment + baseline age
    We do NOT adjust for l1, l2 in final model, because their role is handled by weights.
    """
    X = sm.add_constant(df[["cum_treatment", "age"]].astype(float), has_constant="add")
    y = df["y"].astype(float)

    model = sm.GLM(
        y,
        X,
        family=sm.families.Binomial(),
        freq_weights=df[weight_col],
    ).fit()

    out = pd.DataFrame({
        "term": model.params.index,
        "coef": model.params.values,
        "odds_ratio": np.exp(model.params.values),
        "p_value": model.pvalues.values,
    })
    return out


def summarize_weights(df: pd.DataFrame) -> pd.DataFrame:
    return df["sw_trunc"].describe(percentiles=[0.01, 0.05, 0.5, 0.95, 0.99]).to_frame("sw_trunc")


def main() -> None:
    df = simulate_longitudinal_data()

    logger.info("Outcome rate overall: %.3f", df["y"].mean())
    logger.info("Outcome rate by cumulative treatment:\n%s", df.groupby("cum_treatment")["y"].mean())

    naive = naive_regression(df)
    df_w = estimate_stabilized_weights(df)
    msm = msm_regression(df_w)
    w_summary = summarize_weights(df_w)

    print("\n=== NAIVE ADJUSTED REGRESSION ===")
    print(naive.to_string(index=False))

    print("\n=== MSM (IPW-WEIGHTED) ===")
    print(msm.to_string(index=False))

    print("\n=== WEIGHT DISTRIBUTION ===")
    print(w_summary.to_string())

    print("\n=== SAMPLE OF DATA ===")
    print(df_w.head(10).to_string(index=False))


if __name__ == "__main__":
    main()