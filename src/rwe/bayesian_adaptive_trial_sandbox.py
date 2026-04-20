from __future__ import annotations

import numpy as np
import pandas as pd


# ============================================================
# BAYESIAN ADAPTIVE TRIAL SANDBOX
# ------------------------------------------------------------
# Two-arm trial:
#   - Control
#   - Treatment
#
# Binary endpoint:
#   - success / no success
#
# We update posterior distributions at interim analyses and
# decide whether to:
#   - stop for efficacy
#   - stop for futility
#   - continue
#
# This is a pedagogical Beta-Binomial model.
# ============================================================


SEED = 42
rng = np.random.default_rng(SEED)

# True event/success probabilities used for simulation
P_CONTROL_TRUE = 0.30
P_TREATMENT_TRUE = 0.40

# Prior distributions
PRIOR_A = 1
PRIOR_B = 1

# Trial design
MAX_SAMPLE_PER_ARM = 200
INTERIM_LOOKS = [50, 100, 150, 200]

# Decision thresholds
CLINICAL_DELTA = 0.05
PROB_EFFICACY_THRESHOLD = 0.95
PROB_FUTILITY_THRESHOLD = 0.20

# Posterior Monte Carlo draws
N_POSTERIOR_SAMPLES = 20000


def simulate_arm(n: int, p_true: float) -> np.ndarray:
    """
    Simulate binary outcomes for one treatment arm.
    1 = success
    0 = failure
    """
    return rng.binomial(1, p_true, n)


def posterior_beta_params(successes: int, failures: int, prior_a: float, prior_b: float) -> tuple[float, float]:
    """
    Beta-Binomial conjugate posterior:
      prior: Beta(a, b)
      data : Binomial(successes, failures)
      posterior = Beta(a + successes, b + failures)
    """
    return prior_a + successes, prior_b + failures


def posterior_probabilities(
    a_control: float,
    b_control: float,
    a_treat: float,
    b_treat: float,
    clinical_delta: float = CLINICAL_DELTA,
    n_samples: int = N_POSTERIOR_SAMPLES,
) -> dict:
    """
    Draw posterior samples and compute useful decision probabilities.
    """
    p_control = rng.beta(a_control, b_control, n_samples)
    p_treat = rng.beta(a_treat, b_treat, n_samples)

    diff = p_treat - p_control

    return {
        "post_prob_treat_better": float(np.mean(diff > 0)),
        "post_prob_clinically_meaningful": float(np.mean(diff > clinical_delta)),
        "posterior_mean_control": float(np.mean(p_control)),
        "posterior_mean_treatment": float(np.mean(p_treat)),
        "posterior_mean_diff": float(np.mean(diff)),
    }


def make_decision(
    post_prob_treat_better: float,
    post_prob_clinically_meaningful: float,
    efficacy_threshold: float = PROB_EFFICACY_THRESHOLD,
    futility_threshold: float = PROB_FUTILITY_THRESHOLD,
) -> str:
    """
    Simple adaptive decision rule.
    """
    if post_prob_clinically_meaningful > efficacy_threshold:
        return "STOP_FOR_EFFICACY"

    if post_prob_treat_better < futility_threshold:
        return "STOP_FOR_FUTILITY"

    return "CONTINUE"


def run_trial() -> tuple[pd.DataFrame, str]:
    """
    Simulate one adaptive Bayesian trial with interim looks.
    """
    control_outcomes = simulate_arm(MAX_SAMPLE_PER_ARM, P_CONTROL_TRUE)
    treatment_outcomes = simulate_arm(MAX_SAMPLE_PER_ARM, P_TREATMENT_TRUE)

    rows = []
    final_decision = "CONTINUE"

    for n in INTERIM_LOOKS:
        control_n = control_outcomes[:n]
        treat_n = treatment_outcomes[:n]

        s_control = int(control_n.sum())
        f_control = int(n - s_control)

        s_treat = int(treat_n.sum())
        f_treat = int(n - s_treat)

        a_c, b_c = posterior_beta_params(s_control, f_control, PRIOR_A, PRIOR_B)
        a_t, b_t = posterior_beta_params(s_treat, f_treat, PRIOR_A, PRIOR_B)

        probs = posterior_probabilities(a_c, b_c, a_t, b_t)

        decision = make_decision(
            post_prob_treat_better=probs["post_prob_treat_better"],
            post_prob_clinically_meaningful=probs["post_prob_clinically_meaningful"],
        )

        row = {
            "n_per_arm": n,
            "success_control": s_control,
            "success_treatment": s_treat,
            "observed_rate_control": s_control / n,
            "observed_rate_treatment": s_treat / n,
            "posterior_mean_control": probs["posterior_mean_control"],
            "posterior_mean_treatment": probs["posterior_mean_treatment"],
            "posterior_mean_diff": probs["posterior_mean_diff"],
            "post_prob_treat_better": probs["post_prob_treat_better"],
            "post_prob_clinically_meaningful": probs["post_prob_clinically_meaningful"],
            "decision": decision,
        }
        rows.append(row)

        if decision in {"STOP_FOR_EFFICACY", "STOP_FOR_FUTILITY"}:
            final_decision = decision
            break

    if final_decision == "CONTINUE":
        final_decision = rows[-1]["decision"]

    return pd.DataFrame(rows), final_decision


def simulate_many_trials(n_trials: int = 200) -> pd.DataFrame:
    """
    Evaluate operating characteristics over many simulated trials.
    """
    decisions = []

    for _ in range(n_trials):
        _, final_decision = run_trial()
        decisions.append(final_decision)

    out = pd.Series(decisions).value_counts(normalize=True).rename_axis("decision").reset_index(name="proportion")
    return out


def main() -> None:
    # --------------------------------------------------------
    # 1) Run one illustrative trial
    # --------------------------------------------------------
    one_trial, final_decision = run_trial()

    print("\n=== ONE ADAPTIVE TRIAL ===")
    print(one_trial.to_string(index=False))

    print("\n=== FINAL DECISION ===")
    print(final_decision)

    # --------------------------------------------------------
    # 2) Estimate operating characteristics
    # --------------------------------------------------------
    oc = simulate_many_trials(n_trials=200)

    print("\n=== OPERATING CHARACTERISTICS (200 SIMULATED TRIALS) ===")
    print(oc.to_string(index=False))


if __name__ == "__main__":
    main()