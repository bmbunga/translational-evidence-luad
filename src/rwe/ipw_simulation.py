from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

SEED = 42
N = 5000


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def simulate_data(n: int = N, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # Covariates
    age = rng.normal(65, 10, n)
    severity = rng.normal(0, 1, n)  # latent disease severity
    biomarker = rng.normal(0, 1, n)

    # Treatment assignment:
    # more severe patients are more likely to be treated
    lp_treat = -1.0 + 0.9 * severity + 0.02 * (age - 65) + 0.4 * biomarker
    p_treat = sigmoid(lp_treat)
    treatment = rng.binomial(1, p_treat, n)

    # True outcome model:
    # severity increases risk, treatment reduces risk
    lp_outcome = (
        -2.0
        + 1.1 * severity
        + 0.03 * (age - 65)
        + 0.5 * biomarker
        - 0.8 * treatment   # true protective effect
    )
    p_event = sigmoid(lp_outcome)
    event = rng.binomial(1, p_event, n)

    df = pd.DataFrame({
        "age": age,
        "severity": severity,
        "biomarker": biomarker,
        "treatment": treatment,
        "event": event,
        "p_treat_true": p_treat,
        "p_event_true": p_event,
    })

    return df


def fit_naive_model(df: pd.DataFrame) -> pd.DataFrame:
    X = sm.add_constant(df[["treatment"]])
    y = df["event"]

    model = sm.Logit(y, X).fit(disp=False)
    res = pd.DataFrame({
        "term": model.params.index,
        "coef": model.params.values,
        "odds_ratio": np.exp(model.params.values),
        "p_value": model.pvalues.values,
    })
    return res


def fit_adjusted_model(df: pd.DataFrame) -> pd.DataFrame:
    X = sm.add_constant(df[["treatment", "age", "severity", "biomarker"]])
    y = df["event"]

    model = sm.Logit(y, X).fit(disp=False)
    res = pd.DataFrame({
        "term": model.params.index,
        "coef": model.params.values,
        "odds_ratio": np.exp(model.params.values),
        "p_value": model.pvalues.values,
    })
    return res


def estimate_propensity_score(df: pd.DataFrame) -> pd.DataFrame:
    X = df[["age", "severity", "biomarker"]]
    y = df["treatment"]

    ps_model = LogisticRegression(max_iter=1000)
    ps_model.fit(X, y)

    ps = ps_model.predict_proba(X)[:, 1]
    df = df.copy()
    df["ps"] = ps

    # Stabilized weights
    p_treated = df["treatment"].mean()
    df["sw"] = np.where(
        df["treatment"] == 1,
        p_treated / df["ps"],
        (1 - p_treated) / (1 - df["ps"])
    )

    return df


def truncate_weights(df: pd.DataFrame, lower: float = 0.01, upper: float = 0.99) -> pd.DataFrame:
    df = df.copy()
    lo = df["sw"].quantile(lower)
    hi = df["sw"].quantile(upper)
    df["sw_trunc"] = df["sw"].clip(lo, hi)
    return df


def fit_weighted_model(df: pd.DataFrame, weight_col: str = "sw_trunc") -> pd.DataFrame:
    X = sm.add_constant(df[["treatment"]])
    y = df["event"]

    model = sm.GLM(
        y,
        X,
        family=sm.families.Binomial(),
        freq_weights=df[weight_col],
    ).fit()

    res = pd.DataFrame({
        "term": model.params.index,
        "coef": model.params.values,
        "odds_ratio": np.exp(model.params.values),
        "p_value": model.pvalues.values,
    })
    return res


def summarize_balance(df: pd.DataFrame) -> pd.DataFrame:
    def smd(x_treated, x_control):
        m1 = np.mean(x_treated)
        m0 = np.mean(x_control)
        s1 = np.var(x_treated, ddof=1)
        s0 = np.var(x_control, ddof=1)
        pooled = np.sqrt((s1 + s0) / 2)
        return (m1 - m0) / pooled if pooled > 0 else np.nan

    treated = df["treatment"] == 1
    control = df["treatment"] == 0

    rows = []
    for col in ["age", "severity", "biomarker"]:
        raw_smd = smd(df.loc[treated, col], df.loc[control, col])

        wt_t = df.loc[treated, "sw_trunc"]
        wt_c = df.loc[control, "sw_trunc"]

        # weighted means / vars
        x_t = df.loc[treated, col].values
        x_c = df.loc[control, col].values

        m1_w = np.average(x_t, weights=wt_t)
        m0_w = np.average(x_c, weights=wt_c)

        v1_w = np.average((x_t - m1_w) ** 2, weights=wt_t)
        v0_w = np.average((x_c - m0_w) ** 2, weights=wt_c)
        pooled_w = np.sqrt((v1_w + v0_w) / 2)
        weighted_smd = (m1_w - m0_w) / pooled_w if pooled_w > 0 else np.nan

        rows.append({
            "covariate": col,
            "raw_smd": raw_smd,
            "weighted_smd": weighted_smd,
        })

    return pd.DataFrame(rows)


def summarize_weights(df: pd.DataFrame) -> pd.DataFrame:
    return df["sw_trunc"].describe(percentiles=[0.01, 0.05, 0.5, 0.95, 0.99]).to_frame("weights")


def main() -> None:
    df = simulate_data()

    logger.info("Event rate overall: %.3f", df["event"].mean())
    logger.info("Treatment rate overall: %.3f", df["treatment"].mean())
    logger.info("Event rate by treatment:\n%s", df.groupby("treatment")["event"].mean())

    naive = fit_naive_model(df)
    adjusted = fit_adjusted_model(df)

    df_ps = estimate_propensity_score(df)
    df_ps = truncate_weights(df_ps)

    weighted = fit_weighted_model(df_ps, weight_col="sw_trunc")
    balance = summarize_balance(df_ps)
    weights_summary = summarize_weights(df_ps)

    print("\n=== NAIVE MODEL ===")
    print(naive.to_string(index=False))

    print("\n=== ADJUSTED MODEL (gold-ish reference) ===")
    print(adjusted.to_string(index=False))

    print("\n=== IPW WEIGHTED MODEL ===")
    print(weighted.to_string(index=False))

    print("\n=== BALANCE (SMD) ===")
    print(balance.to_string(index=False))

    print("\n=== WEIGHT DISTRIBUTION ===")
    print(weights_summary.to_string())


if __name__ == "__main__":
    main()