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
N = 4000
TREAT_WINDOW = 30
FOLLOWUP_DAYS = 60


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def simulate_baseline(n: int = N, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    age = rng.normal(65, 10, n)
    severity = rng.normal(0, 1, n)

    return pd.DataFrame({
        "patient_id": np.arange(n),
        "age": age,
        "severity": severity,
    })


def simulate_patient_trajectories(
    df: pd.DataFrame,
    treat_window: int = TREAT_WINDOW,
    followup_days: int = FOLLOWUP_DAYS,
    seed: int = SEED,
) -> pd.DataFrame:
    """
    Simulate:
    - treatment initiation day
    - event day
    Treatment is more likely in severe patients.
    Treatment becomes protective after initiation.
    """
    rng = np.random.default_rng(seed + 1)
    rows = []

    for _, row in df.iterrows():
        patient_id = int(row["patient_id"])
        age = row["age"]
        severity = row["severity"]

        treated = False
        treatment_day = np.nan
        event_day = np.nan

        for day in range(1, followup_days + 1):
            # initiation hazard, only during treatment window
            if (not treated) and (day <= treat_window):
                lp_treat = -3.6 + 0.85 * severity + 0.012 * (age - 65) + 0.05 * day
                p_treat = sigmoid(lp_treat)
                if rng.uniform() < p_treat:
                    treated = True
                    treatment_day = day

            # event hazard
            # baseline event risk
            lp_event = -5.2 + 0.95 * severity + 0.018 * (age - 65) + 0.02 * day

            # treatment reduces risk after initiation
            if treated:
                lp_event += -1.15

            p_event = sigmoid(lp_event)

            if rng.uniform() < p_event:
                event_day = day
                break

        rows.append({
            "patient_id": patient_id,
            "age": age,
            "severity": severity,
            "treatment_day": treatment_day,
            "event_day": event_day,
            "treated_within_30d": int(not pd.isna(treatment_day) and treatment_day <= treat_window),
            "event_within_60d": int(not pd.isna(event_day) and event_day <= followup_days),
        })

    return pd.DataFrame(rows)


def naive_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """
    Naive comparison:
    eventually treated within 30d vs not,
    with 60-day event as outcome.
    """
    X = sm.add_constant(df[["treated_within_30d"]].astype(float), has_constant="add")
    y = pd.to_numeric(df["event_within_60d"], errors="coerce").astype(float)

    model = sm.Logit(y, X).fit(disp=False)

    out = pd.DataFrame({
        "term": model.params.index,
        "coef": model.params.values,
        "odds_ratio": np.exp(model.params.values),
        "p_value": model.pvalues.values,
    })
    return out


def build_clones(df: pd.DataFrame, treat_window: int = TREAT_WINDOW) -> pd.DataFrame:
    a = df.copy()
    a["strategy"] = "treat_within_30d"

    b = df.copy()
    b["strategy"] = "no_treat_within_30d"

    clones = pd.concat([a, b], ignore_index=True)

    def artificial_censor_day(row):
        tx_day = row["treatment_day"]

        if row["strategy"] == "treat_within_30d":
            # must initiate by day 30
            if pd.isna(tx_day) or tx_day > treat_window:
                return treat_window
            return np.nan

        if row["strategy"] == "no_treat_within_30d":
            # deviates if treatment occurs within 30 days
            if not pd.isna(tx_day) and tx_day <= treat_window:
                return tx_day
            return np.nan

        return np.nan

    clones["artificial_censor_day"] = clones.apply(artificial_censor_day, axis=1)
    return clones


def expand_person_time(
    clones: pd.DataFrame,
    followup_days: int = FOLLOWUP_DAYS,
) -> pd.DataFrame:
    rows = []

    for _, row in clones.iterrows():
        patient_id = row["patient_id"]
        strategy = row["strategy"]
        age = row["age"]
        severity = row["severity"]
        event_day = row["event_day"]
        censor_day = row["artificial_censor_day"]

        stop_candidates = [followup_days]
        if not pd.isna(event_day):
            stop_candidates.append(int(event_day))
        if not pd.isna(censor_day):
            stop_candidates.append(int(censor_day))

        stop_day = min(stop_candidates)

        for day in range(1, stop_day + 1):
            event = int((not pd.isna(event_day)) and (day == int(event_day)) and (day <= stop_day))
            artificial_censor = int((not pd.isna(censor_day)) and (day == int(censor_day)))

            # if same day, prioritize event over censor
            if event == 1:
                artificial_censor = 0

            rows.append({
                "patient_id": patient_id,
                "strategy": strategy,
                "day": day,
                "age": age,
                "severity": severity,
                "event": event,
                "artificial_censor": artificial_censor,
            })

            if event == 1 or artificial_censor == 1:
                break

    return pd.DataFrame(rows)


def estimate_ipcw_weights(pt: pd.DataFrame) -> pd.DataFrame:
    df = pt.copy()

    df["not_censored_today"] = 1 - df["artificial_censor"]
    df["not_censored_today"] = pd.to_numeric(df["not_censored_today"], errors="coerce").astype(float)

    # denominator model
    X = pd.get_dummies(df[["strategy", "day", "age", "severity"]], drop_first=True)
    X = X.apply(pd.to_numeric, errors="coerce").astype(float)
    X["day_sq"] = df["day"].astype(float) ** 2
    X = sm.add_constant(X, has_constant="add")

    y = pd.to_numeric(df["not_censored_today"], errors="coerce").astype(float)

    denom_data = pd.concat([y.rename("y"), X], axis=1).dropna()
    y_denom = denom_data["y"].astype(float)
    X_denom = denom_data.drop(columns="y").astype(float)

    denom_model = sm.GLM(y_denom, X_denom, family=sm.families.Binomial()).fit()
    df.loc[denom_data.index, "p_not_censored"] = denom_model.predict(X_denom)

    # numerator model
    X_num = pd.get_dummies(df[["strategy", "day"]], drop_first=True)
    X_num = X_num.apply(pd.to_numeric, errors="coerce").astype(float)
    X_num["day_sq"] = df["day"].astype(float) ** 2
    X_num = sm.add_constant(X_num, has_constant="add")

    num_data = pd.concat([y.rename("y"), X_num], axis=1).dropna()
    y_num = num_data["y"].astype(float)
    X_num_clean = num_data.drop(columns="y").astype(float)

    num_model = sm.GLM(y_num, X_num_clean, family=sm.families.Binomial()).fit()
    df.loc[num_data.index, "p_not_censored_num"] = num_model.predict(X_num_clean)

    df["sw_increment"] = df["p_not_censored_num"] / df["p_not_censored"]

    df["clone_id"] = df["patient_id"].astype(str) + "_" + df["strategy"]
    df["ipcw"] = df.groupby("clone_id")["sw_increment"].cumprod()

    lo = df["ipcw"].quantile(0.01)
    hi = df["ipcw"].quantile(0.99)
    df["ipcw_trunc"] = df["ipcw"].clip(lo, hi)

    return df


def fit_ccw_model(df: pd.DataFrame, weight_col: str = "ipcw_trunc") -> pd.DataFrame:
    tmp = df.copy()
    tmp["strategy_binary"] = (tmp["strategy"] == "treat_within_30d").astype(int)

    X = tmp[["strategy_binary", "day"]].copy()
    X["day_sq"] = tmp["day"] ** 2
    X = X.astype(float)
    X = sm.add_constant(X, has_constant="add")
    y = tmp["event"].astype(float)

    model = sm.GLM(
        y,
        X,
        family=sm.families.Binomial(),
        freq_weights=tmp[weight_col],
    ).fit()

    out = pd.DataFrame({
        "term": model.params.index,
        "coef": model.params.values,
        "odds_ratio": np.exp(model.params.values),
        "p_value": model.pvalues.values,
    })
    return out


def summarize_weights(df: pd.DataFrame) -> pd.DataFrame:
    return df["ipcw_trunc"].describe(percentiles=[0.01, 0.05, 0.5, 0.95, 0.99]).to_frame("ipcw")


def main() -> None:
    baseline = simulate_baseline()
    observed = simulate_patient_trajectories(baseline)

    logger.info("Event risk by eventual treatment group:\n%s",
                observed.groupby("treated_within_30d")["event_within_60d"].mean())
    logger.info("Treatment rate overall: %.3f", observed["treated_within_30d"].mean())

    naive = naive_analysis(observed)

    clones = build_clones(observed)
    pt = expand_person_time(clones)
    pt_w = estimate_ipcw_weights(pt)
    ccw = fit_ccw_model(pt_w)
    weight_summary = summarize_weights(pt_w)

    print("\n=== NAIVE ANALYSIS ===")
    print(naive.to_string(index=False))

    print("\n=== CLONE-CENSOR-WEIGHT ANALYSIS ===")
    print(ccw.to_string(index=False))

    print("\n=== IPCW DISTRIBUTION ===")
    print(weight_summary.to_string())

    print("\n=== PERSON-TIME SAMPLE ===")
    print(pt_w.head(12).to_string(index=False))


if __name__ == "__main__":
    main()