from __future__ import annotations

import logging
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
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

    age = rng.normal(65, 10, n)
    biomarker = rng.normal(0, 1, n)
    severity = rng.normal(0, 1, n)

    # Treatment assignment with confounding
    lp_treat = -0.4 + 0.5 * severity + 0.4 * biomarker + 0.02 * (age - 65)
    p_treat = sigmoid(lp_treat)
    treatment = rng.binomial(1, p_treat, n)

    # True heterogeneous treatment effect
    true_tau = -0.2 - 0.6 * (biomarker > 0).astype(float) - 0.2 * (severity < 0).astype(float)

    # Baseline risk
    mu0 = -2.0 + 0.6 * severity + 0.5 * biomarker + 0.03 * (age - 65)

    # Potential outcomes on probability scale through logit
    p_y0 = sigmoid(mu0)
    p_y1 = sigmoid(mu0 + true_tau)

    y0 = rng.binomial(1, p_y0, n)
    y1 = rng.binomial(1, p_y1, n)

    y = np.where(treatment == 1, y1, y0)

    df = pd.DataFrame({
        "age": age,
        "biomarker": biomarker,
        "severity": severity,
        "treatment": treatment,
        "y": y,
        "true_tau": true_tau,
        "p_treat": p_treat,
    })
    return df


def estimate_propensity(df: pd.DataFrame) -> pd.DataFrame:
    X = df[["age", "biomarker", "severity"]]
    y = df["treatment"]

    model = LogisticRegression(max_iter=1000, random_state=SEED)
    model.fit(X, y)

    out = df.copy()
    out["ps_hat"] = model.predict_proba(X)[:, 1]
    return out


def t_learner(df: pd.DataFrame) -> pd.DataFrame:
    X = df[["age", "biomarker", "severity"]]
    y = df["y"]
    a = df["treatment"]

    model_treated = RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=20,
        random_state=SEED,
    )
    model_control = RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=20,
        random_state=SEED,
    )

    model_treated.fit(X[a == 1], y[a == 1])
    model_control.fit(X[a == 0], y[a == 0])

    mu1_hat = model_treated.predict(X)
    mu0_hat = model_control.predict(X)

    out = df.copy()
    out["mu1_hat_t"] = mu1_hat
    out["mu0_hat_t"] = mu0_hat
    out["cate_t"] = mu1_hat - mu0_hat
    return out


def x_learner(df: pd.DataFrame) -> pd.DataFrame:
    X = df[["age", "biomarker", "severity"]]
    y = df["y"]
    a = df["treatment"]

    # Step 1: outcome models
    m1 = RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=20,
        random_state=SEED,
    )
    m0 = RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=20,
        random_state=SEED,
    )

    m1.fit(X[a == 1], y[a == 1])
    m0.fit(X[a == 0], y[a == 0])

    mu1_hat = m1.predict(X)
    mu0_hat = m0.predict(X)

    # Step 2: imputed treatment effects
    d1 = y[a == 1] - mu0_hat[a == 1]
    d0 = mu1_hat[a == 0] - y[a == 0]

    # Step 3: effect models
    tau1_model = RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=20,
        random_state=SEED,
    )
    tau0_model = RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=20,
        random_state=SEED,
    )

    tau1_model.fit(X[a == 1], d1)
    tau0_model.fit(X[a == 0], d0)

    tau1_hat = tau1_model.predict(X)
    tau0_hat = tau0_model.predict(X)

    # Step 4: combine using propensity scores
    g = df["ps_hat"].values
    cate_x = g * tau0_hat + (1 - g) * tau1_hat

    out = df.copy()
    out["mu1_hat_x"] = mu1_hat
    out["mu0_hat_x"] = mu0_hat
    out["cate_x"] = cate_x
    return out


def summarize_ate(df: pd.DataFrame) -> pd.DataFrame:
    crude_risk_treated = df.loc[df["treatment"] == 1, "y"].mean()
    crude_risk_control = df.loc[df["treatment"] == 0, "y"].mean()

    out = pd.DataFrame({
        "metric": [
            "true_ate_on_logit_scale",
            "crude_risk_difference",
            "estimated_ate_t_learner",
            "estimated_ate_x_learner",
        ],
        "value": [
            df["true_tau"].mean(),
            crude_risk_treated - crude_risk_control,
            df["cate_t"].mean(),
            df["cate_x"].mean(),
        ],
    })
    return out


def subgroup_summary(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["biomarker_group"] = np.where(out["biomarker"] > 0, "high_biomarker", "low_biomarker")
    out["severity_group"] = np.where(out["severity"] > 0, "high_severity", "low_severity")

    rows = []

    group_defs = [
        ("high_biomarker", out[out["biomarker_group"] == "high_biomarker"]),
        ("low_biomarker", out[out["biomarker_group"] == "low_biomarker"]),
        ("high_severity", out[out["severity_group"] == "high_severity"]),
        ("low_severity", out[out["severity_group"] == "low_severity"]),
    ]

    for group_name, subset in group_defs:
        rows.append({
            "group": group_name,
            "n": subset.shape[0],
            "mean_true_tau": subset["true_tau"].mean(),
            "mean_cate_t": subset["cate_t"].mean(),
            "mean_cate_x": subset["cate_x"].mean(),
        })

    return pd.DataFrame(rows)


def ranking_summary(df: pd.DataFrame, cate_col: str) -> pd.DataFrame:
    out = df.copy()
    out["cate_quintile"] = pd.qcut(out[cate_col], 5, labels=False, duplicates="drop")

    rows = []
    for q in sorted(out["cate_quintile"].dropna().unique()):
        subset = out[out["cate_quintile"] == q]
        rows.append({
            "learner": cate_col,
            "cate_quintile": int(q),
            "n": subset.shape[0],
            "mean_cate_hat": subset[cate_col].mean(),
            "mean_true_tau": subset["true_tau"].mean(),
            "mean_biomarker": subset["biomarker"].mean(),
            "mean_severity": subset["severity"].mean(),
        })

    return pd.DataFrame(rows)


def main() -> None:
    df = simulate_data()
    df = estimate_propensity(df)
    df = t_learner(df)
    df = x_learner(df)

    ate = summarize_ate(df)
    subgroup = subgroup_summary(df)
    ranking_t = ranking_summary(df, "cate_t")
    ranking_x = ranking_summary(df, "cate_x")

    print("\n=== ATE SUMMARY ===")
    print(ate.to_string(index=False))

    print("\n=== SUBGROUP SUMMARY ===")
    print(subgroup.to_string(index=False))

    print("\n=== RANKING SUMMARY - T LEARNER ===")
    print(ranking_t.to_string(index=False))

    print("\n=== RANKING SUMMARY - X LEARNER ===")
    print(ranking_x.to_string(index=False))

    print("\n=== SAMPLE ===")
    print(
        df[[
            "age", "biomarker", "severity", "treatment", "y",
            "true_tau", "cate_t", "cate_x"
        ]].head(10).to_string(index=False)
    )


if __name__ == "__main__":
    main()