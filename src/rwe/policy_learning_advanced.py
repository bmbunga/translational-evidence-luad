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

    # treatment assignment with confounding
    lp_treat = -0.4 + 0.5 * severity + 0.4 * biomarker + 0.02 * (age - 65)
    p_treat = sigmoid(lp_treat)
    treatment = rng.binomial(1, p_treat, n)

    # heterogeneous treatment effect on logit scale
    true_tau = -0.2 - 0.6 * (biomarker > 0).astype(float) - 0.2 * (severity < 0).astype(float)

    mu0 = -2.0 + 0.6 * severity + 0.5 * biomarker + 0.03 * (age - 65)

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
        "y0": y0,
        "y1": y1,
        "p_y0": p_y0,
        "p_y1": p_y1,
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

    d1 = y[a == 1] - mu0_hat[a == 1]
    d0 = mu1_hat[a == 0] - y[a == 0]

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

    g = df["ps_hat"].values
    cate_x = g * tau0_hat + (1 - g) * tau1_hat

    out = df.copy()
    out["cate_x"] = cate_x
    return out


def add_policies(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    # benchmark policies
    out["policy_treat_none"] = 0
    out["policy_treat_all"] = 1

    # threshold-based learned policies
    out["policy_t"] = (out["cate_t"] < -0.05).astype(int)
    out["policy_x"] = (out["cate_x"] < -0.05).astype(int)

    # oracle policy (only possible in simulation)
    out["policy_oracle"] = (out["true_tau"] < 0).astype(int)

    return out


def evaluate_policy(df: pd.DataFrame, policy_col: str) -> dict:
    """
    Since this is simulation, we can evaluate the policy against the true potential outcomes.
    If policy = 1, realized outcome under policy would be y1; else y0.
    Lower risk is better.
    """
    action = df[policy_col].values
    outcome_under_policy = np.where(action == 1, df["y1"].values, df["y0"].values)

    treated = df[df[policy_col] == 1]
    untreated = df[df[policy_col] == 0]

    return {
        "policy": policy_col,
        "treat_rate": action.mean(),
        "mean_outcome_under_policy": outcome_under_policy.mean(),
        "mean_true_tau_treated": treated["true_tau"].mean() if len(treated) > 0 else np.nan,
        "mean_true_tau_untreated": untreated["true_tau"].mean() if len(untreated) > 0 else np.nan,
        "mean_biomarker_treated": treated["biomarker"].mean() if len(treated) > 0 else np.nan,
        "mean_biomarker_untreated": untreated["biomarker"].mean() if len(untreated) > 0 else np.nan,
    }


def policy_summary(df: pd.DataFrame) -> pd.DataFrame:
    policies = [
        "policy_treat_none",
        "policy_treat_all",
        "policy_t",
        "policy_x",
        "policy_oracle",
    ]
    rows = [evaluate_policy(df, p) for p in policies]
    out = pd.DataFrame(rows).sort_values("mean_outcome_under_policy")
    return out


def policy_overlap_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for col in ["policy_t", "policy_x", "policy_oracle"]:
        rows.append({
            "policy": col,
            "treat_rate": df[col].mean(),
            "agreement_with_oracle": (df[col] == df["policy_oracle"]).mean(),
        })

    return pd.DataFrame(rows)


def main() -> None:
    df = simulate_data()
    df = estimate_propensity(df)
    df = t_learner(df)
    df = x_learner(df)
    df = add_policies(df)

    summary = policy_summary(df)
    overlap = policy_overlap_summary(df)

    print("\n=== POLICY SUMMARY ===")
    print(summary.to_string(index=False))

    print("\n=== POLICY OVERLAP WITH ORACLE ===")
    print(overlap.to_string(index=False))

    print("\n=== SAMPLE ===")
    print(
        df[[
            "age", "biomarker", "severity",
            "true_tau", "cate_t", "cate_x",
            "policy_t", "policy_x", "policy_oracle"
        ]].head(12).to_string(index=False)
    )


if __name__ == "__main__":
    main()