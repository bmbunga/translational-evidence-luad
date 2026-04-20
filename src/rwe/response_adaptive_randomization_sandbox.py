from __future__ import annotations

import numpy as np
import pandas as pd

SEED = 42
rng = np.random.default_rng(SEED)

BATCH_SIZE = 50
N_BATCHES = 4

P_CONTROL = 0.30
P_TREAT = 0.40


def simulate_batch(n: int, p_treat_alloc: float) -> pd.DataFrame:
    treatment = rng.binomial(1, p_treat_alloc, n)
    p = np.where(treatment == 1, P_TREAT, P_CONTROL)
    y = rng.binomial(1, p, n)

    return pd.DataFrame({
        "treatment": treatment,
        "y": y,
    })


def posterior_prob_treatment_better(df: pd.DataFrame, n_draws: int = 20000) -> float:
    control = df[df["treatment"] == 0]["y"]
    treat = df[df["treatment"] == 1]["y"]

    a_c = 1 + control.sum()
    b_c = 1 + len(control) - control.sum()

    a_t = 1 + treat.sum()
    b_t = 1 + len(treat) - treat.sum()

    p_c = rng.beta(a_c, b_c, n_draws)
    p_t = rng.beta(a_t, b_t, n_draws)

    return float(np.mean(p_t > p_c))


def allocation_rule(prob_better: float) -> float:
    """
    Very simple adaptive randomization rule.
    """
    if prob_better > 0.90:
        return 0.75
    if prob_better < 0.10:
        return 0.25
    return 0.50


def main():
    all_data = []
    alloc = 0.50

    history = []

    for batch in range(1, N_BATCHES + 1):
        df_batch = simulate_batch(BATCH_SIZE, alloc)
        df_batch["batch"] = batch
        all_data.append(df_batch)

        df_all = pd.concat(all_data, ignore_index=True)
        prob_better = posterior_prob_treatment_better(df_all)

        history.append({
            "batch": batch,
            "current_allocation_to_treatment": alloc,
            "post_prob_treat_better": prob_better,
        })

        alloc = allocation_rule(prob_better)

    history_df = pd.DataFrame(history)

    print("\n=== RESPONSE-ADAPTIVE RANDOMIZATION HISTORY ===")
    print(history_df.to_string(index=False))


if __name__ == "__main__":
    main()