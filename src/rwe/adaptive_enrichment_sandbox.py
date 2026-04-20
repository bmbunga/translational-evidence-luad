from __future__ import annotations

import numpy as np
import pandas as pd

SEED = 42
rng = np.random.default_rng(SEED)

N = 300
INTERIM_N = 150

# True success probabilities
P_CONTROL_POS = 0.30
P_TREAT_POS = 0.50

P_CONTROL_NEG = 0.30
P_TREAT_NEG = 0.34


def simulate_patients(n: int) -> pd.DataFrame:
    biomarker = rng.binomial(1, 0.5, n)
    treatment = rng.binomial(1, 0.5, n)

    p = np.where(
        (biomarker == 1) & (treatment == 1), P_TREAT_POS,
        np.where(
            (biomarker == 1) & (treatment == 0), P_CONTROL_POS,
            np.where(
                (biomarker == 0) & (treatment == 1), P_TREAT_NEG,
                P_CONTROL_NEG
            )
        )
    )

    y = rng.binomial(1, p, n)

    return pd.DataFrame({
        "biomarker": biomarker,
        "treatment": treatment,
        "y": y,
    })


def posterior_prob_superiority(df: pd.DataFrame, subgroup=None, n_draws: int = 20000) -> float:
    tmp = df.copy()
    if subgroup is not None:
        tmp = tmp[tmp["biomarker"] == subgroup]

    control = tmp[tmp["treatment"] == 0]["y"]
    treat = tmp[tmp["treatment"] == 1]["y"]

    a_c = 1 + control.sum()
    b_c = 1 + len(control) - control.sum()

    a_t = 1 + treat.sum()
    b_t = 1 + len(treat) - treat.sum()

    p_c = rng.beta(a_c, b_c, n_draws)
    p_t = rng.beta(a_t, b_t, n_draws)

    return float(np.mean((p_t - p_c) > 0.05))


def make_decision(df: pd.DataFrame) -> str:
    p_all = posterior_prob_superiority(df, subgroup=None)
    p_pos = posterior_prob_superiority(df, subgroup=1)
    p_neg = posterior_prob_superiority(df, subgroup=0)

    if p_all > 0.95:
        return "CONTINUE_ALL"

    if p_pos > 0.90 and p_neg < 0.30:
        return "ENRICH_BIOMARKER_POS"

    if p_pos < 0.20 and p_neg < 0.20:
        return "STOP_FOR_FUTILITY"

    return "CONTINUE_AND_REASSESS"


def main():
    df = simulate_patients(N)
    interim = df.iloc[:INTERIM_N].copy()

    decision = make_decision(interim)

    print("\n=== INTERIM BIOMARKER ADAPTIVE ENRICHMENT ===")
    print(f"N interim = {INTERIM_N}")
    print(f"Decision = {decision}")


if __name__ == "__main__":
    main()