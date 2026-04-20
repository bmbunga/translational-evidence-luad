from __future__ import annotations

import numpy as np
import pandas as pd

SEED = 42
rng = np.random.default_rng(SEED)

# Example observed data
N_CONTROL = 120
N_TREAT = 120
SUCCESS_CONTROL = 36
SUCCESS_TREAT = 52

CLINICAL_DELTA = 0.05


def posterior_probabilities(n_draws: int = 50000) -> dict:
    a_c = 1 + SUCCESS_CONTROL
    b_c = 1 + (N_CONTROL - SUCCESS_CONTROL)

    a_t = 1 + SUCCESS_TREAT
    b_t = 1 + (N_TREAT - SUCCESS_TREAT)

    p_c = rng.beta(a_c, b_c, n_draws)
    p_t = rng.beta(a_t, b_t, n_draws)

    diff = p_t - p_c

    return {
        "posterior_mean_control": float(np.mean(p_c)),
        "posterior_mean_treatment": float(np.mean(p_t)),
        "posterior_mean_diff": float(np.mean(diff)),
        "prob_any_benefit": float(np.mean(diff > 0)),
        "prob_clinically_meaningful_benefit": float(np.mean(diff > CLINICAL_DELTA)),
    }


def go_nogo_rule(prob_clinical: float) -> str:
    if prob_clinical > 0.80:
        return "GO"
    if prob_clinical >= 0.40:
        return "CONDITIONAL_GO"
    return "NO_GO"


def main():
    probs = posterior_probabilities()
    decision = go_nogo_rule(probs["prob_clinically_meaningful_benefit"])

    out = pd.DataFrame({
        "metric": list(probs.keys()) + ["decision"],
        "value": list(probs.values()) + [decision],
    })

    print("\n=== BAYESIAN GO / NO-GO SUMMARY ===")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()