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
N = 3000
MAX_DAY = 30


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


def simulate_patient_trajectories(df: pd.DataFrame, max_day: int = MAX_DAY, seed: int = SEED) -> pd.DataFrame:
    """
    Simulate:
    - day of treatment initiation (or none within 30 days)
    - day of event (or none within 30 days)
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

        for day in range(1, max_day + 1):
            # probability of treatment initiation if not yet treated
            if not treated:
                lp_treat = -4.0 + 0.8 * severity + 0.01 * (age - 65) + 0.08 * day
                p_treat = sigmoid(lp_treat)
                if rng.uniform() < p_treat:
                    treated = True
                    treatment_day = day

            # event hazard for the day
            # treatment reduces risk after initiation
            treat_effect = -0.9 if treated else 0.0
            lp_event = -4.7 + 1.0 * severity + 0.02 * (age - 65) + 0.03 * day + treat_effect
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
            "treated_within_30d": int(not pd.isna(treatment_day) and treatment_day <= max_day),
            "event_within_30d": int(not pd.isna(event_day) and event_day <= max_day),
        })

    return pd.DataFrame(rows)


def naive_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """
    Naive analysis:
    compare event by day 30 between those eventually treated within 30 days vs not,
    ignoring immortal time bias.
    """
    X = sm.add_constant(df[["treated_within_30d"]])
    y = df["event_within_30d"]

    model = sm.Logit(y, X).fit(disp=False)

    out = pd.DataFrame({
        "term": model.params.index,
        "coef": model.params.values,
        "odds_ratio": np.exp(model.params.values),
        "p_value": model.pvalues.values,
    })
    return out


def build_clones(df: pd.DataFrame, max_day: int = MAX_DAY) -> pd.DataFrame:
    """
    Clone each patient into two strategies:
    - initiate within 30d
    - no initiation within 30d
    """
    a = df.copy()
    a["strategy"] = "treat_within_30d"

    b = df.copy()
    b["strategy"] = "no_treat_within_30d"

    clones = pd.concat([a, b], ignore_index=True)

    def artificial_censor_day(row):
        tx_day = row["treatment_day"]

        if row["strategy"] == "treat_within_30d":
            # censored at day 30 if not treated by day 30
            if pd.isna(tx_day) or tx_day > max_day:
                return max_day
            return np.nan

        if row["strategy"] == "no_treat_within_30d":
            # censored when treatment starts within 30 days
            if not pd.isna(tx_day) and tx_day <= max_day:
                return tx_day
            return np.nan

        return np.nan

    clones["artificial_censor_day"] = clones.apply(artificial_censor_day, axis=1)
    return clones


def expand_person_time(clones: pd.DataFrame, max_day: int = MAX_DAY) -> pd.DataFrame:
    """
    Expand to person-day format up to the earliest of:
    - event day
    - artificial censoring day
    - administrative end
    """
    rows = []

    for _, row in clones.iterrows():
        patient_id = row["patient_id"]
        strategy = row["strategy"]
        age = row["age"]
        severity = row["severity"]
        event_day = row["event_day"]
        censor_day = row["artificial_censor_day"]

        stop_day_candidates = [max_day]
        if not pd.isna(event_day):
            stop_day_candidates.append(int(event_day))
        if not pd.isna(censor_day):
            stop_day_candidates.append(int(censor_day))

        stop_day = min(stop_day_candidates)

        for day in range(1, stop_day + 1):
            event = int((not pd.isna(event_day)) and (day == int(event_day)) and (day <= stop_day))
            artificial_censor = int((not pd.isna(censor_day)) and (day == int(censor_day)))

            # if event and censor happen same day, keep event priority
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

    # outcome for censoring model = not censored today
    df["not_censored_today"] = 1 - df["artificial_censor"]
    df["not_censored_today"] = pd.to_numeric(df["not_censored_today"], errors="coerce").astype(float)

    # denominator model
    X = pd.get_dummies(df[["strategy", "day", "age", "severity"]], drop_first=True)
    X = X.apply(pd.to_numeric, errors="coerce").astype(float)
    X = sm.add_constant(X, has_constant="add")
    y = pd.to_numeric(df["not_censored_today"], errors="coerce").astype(float)

    denom_data = pd.concat([y.rename("y"), X], axis=1).dropna()
    y_denom = denom_data["y"].astype(float)
    X_denom = denom_data.drop(columns="y").astype(float)

    denom_model = sm.Logit(y_denom, X_denom).fit(disp=False)
    df.loc[denom_data.index, "p_not_censored"] = denom_model.predict(X_denom)

    # numerator model
    X_num = pd.get_dummies(df[["strategy", "day"]], drop_first=True)
    X_num = X_num.apply(pd.to_numeric, errors="coerce").astype(float)
    X_num = sm.add_constant(X_num, has_constant="add")

    num_data = pd.concat([y.rename("y"), X_num], axis=1).dropna()
    y_num = num_data["y"].astype(float)
    X_num_clean = num_data.drop(columns="y").astype(float)
    
    print("\nDEBUG y_num dtypes:")
    print(y_num.dtype)

    print("\nDEBUG X_num_clean dtypes:")
    print(X_num_clean.dtypes)

    print("\nDEBUG X_num_clean head:")
    print(X_num_clean.head())
    
    num_model = sm.Logit(y_num, X_num_clean).fit(disp=False)
    df.loc[num_data.index, "p_not_censored_num"] = num_model.predict(X_num_clean)

    # incremental stabilized weight
    df["sw_increment"] = df["p_not_censored_num"] / df["p_not_censored"]

    # cumulative product by patient-clone
    df["clone_id"] = df["patient_id"].astype(str) + "_" + df["strategy"]
    df["ipcw"] = df.groupby("clone_id")["sw_increment"].cumprod()

    # truncate
    lo = df["ipcw"].quantile(0.01)
    hi = df["ipcw"].quantile(0.99)
    df["ipcw_trunc"] = df["ipcw"].clip(lo, hi)

    return df


def fit_ccw_model(df: pd.DataFrame, weight_col: str = "ipcw_trunc") -> pd.DataFrame:
    """
    Weighted pooled logistic regression:
    event ~ strategy + day
    """
    tmp = df.copy()
    tmp["strategy_binary"] = (tmp["strategy"] == "treat_within_30d").astype(int)

    X = tmp[["strategy_binary", "day"]].copy()
    X["day_sq"] = tmp["day"] ** 2
    X = X.astype(float)   # 👈 AJOUT
    X = sm.add_constant(X)
    y = tmp["event"]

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

    logger.info("Observed event risk by eventual treatment group:\n%s",
                observed.groupby("treated_within_30d")["event_within_30d"].mean())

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