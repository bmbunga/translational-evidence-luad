from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

SEED = 42
N_MAX = 400
N_TIME = 6

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "luad_proliferation_score_dataset.parquet"


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def load_luad_baseline(n_max: int = N_MAX) -> pd.DataFrame:
    df = pd.read_parquet(INPUT_PATH).copy()

    keep_cols = [
        "patient_id",
        "age",
        "Tumor_purity",
        "CD274",
        "proliferation_score",
        "pathologic_stage",
    ]
    keep_cols = [c for c in keep_cols if c in df.columns]
    df = df[keep_cols].dropna().copy()

    # stage numeric proxy
    stage_map = {
        "stagei": 1,
        "stageii": 2,
        "stageiii": 3,
        "stageiv": 4,
        "Stage I": 1,
        "Stage II": 2,
        "Stage III": 3,
        "Stage IV": 4,
    }
    if "pathologic_stage" in df.columns:
        df["stage_num"] = (
            df["pathologic_stage"]
            .astype(str)
            .str.lower()
            .map(stage_map)
            .fillna(2)
        )
    else:
        df["stage_num"] = 2

    df = df.head(n_max).reset_index(drop=True)
    return df


def simulate_longitudinal_luad(df: pd.DataFrame, n_time: int = N_TIME, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    rows = []

    for _, row in df.iterrows():
        patient_id = row["patient_id"]
        age = float(row["age"])
        purity = float(row["Tumor_purity"])
        cd274 = float(row["CD274"])
        prolif = float(row["proliferation_score"])
        stage = float(row["stage_num"])

        # baseline latent tumor state
        tumor_state = (
            0.8 * prolif
            + 0.4 * stage
            - 0.3 * purity
            + 0.15 * cd274
            + rng.normal(0, 0.5)
        )

        event_occurred = 0

        prev_treatment = 0

        for t in range(n_time):
            if event_occurred == 1:
                break

            # treatment probability depends on current tumor state
            lp_treat = (
                -1.0
                + 0.9 * tumor_state
                + 0.25 * prolif
                + 0.10 * cd274
                + 0.05 * (age - 65) / 10
                + 0.15 * prev_treatment
            )
            p_treat = sigmoid(lp_treat)
            treatment = rng.binomial(1, p_treat)

            # tumor state transition:
            # current state depends on previous state and treatment
            next_tumor_state = (
                0.70 * tumor_state
                - 0.55 * treatment   # treatment beneficial
                + 0.20 * prolif
                + 0.08 * stage
                - 0.08 * purity
                + rng.normal(0, 0.45)
            )

            # event hazard depends on current tumor state and treatment history
            lp_event = (
                -3.2
                + 0.85 * tumor_state
                + 0.08 * stage
                + 0.03 * (age - 65)
                - 0.35 * treatment
            )
            p_event = sigmoid(lp_event)
            event = rng.binomial(1, p_event)

            rows.append({
                "patient_id": patient_id,
                "time": t,
                "age": age,
                "Tumor_purity": purity,
                "CD274": cd274,
                "proliferation_score": prolif,
                "stage_num": stage,
                "tumor_state": tumor_state,
                "treatment": treatment,
                "event": event,
                "prev_treatment": prev_treatment,
            })

            tumor_state = next_tumor_state
            prev_treatment = treatment

            if event == 1:
                event_occurred = 1

    return pd.DataFrame(rows)


def build_patient_level_outcome(df_long: pd.DataFrame) -> pd.DataFrame:
    grouped = df_long.groupby("patient_id")

    out = grouped.agg({
        "event": "max",
        "treatment": "sum",
        "age": "first",
        "Tumor_purity": "first",
        "CD274": "first",
        "proliferation_score": "first",
        "stage_num": "first",
    }).reset_index()

    # last observed tumor state
    last_tumor_state = (
        df_long.sort_values(["patient_id", "time"])
        .groupby("patient_id")["tumor_state"]
        .last()
        .reset_index(name="last_tumor_state")
    )

    out = out.merge(last_tumor_state, on="patient_id", how="left")
    out = out.rename(columns={"treatment": "cum_treatment"})
    return out


def fit_naive_model(df_patient: pd.DataFrame) -> pd.DataFrame:
    """
    Naive model adjusts for last tumor state, which is affected by prior treatment.
    """
    X = sm.add_constant(
        df_patient[[
            "cum_treatment",
            "age",
            "Tumor_purity",
            "proliferation_score",
            "stage_num",
            "last_tumor_state",
        ]].astype(float),
        has_constant="add",
    )
    y = df_patient["event"].astype(float)

    model = sm.Logit(y, X).fit(disp=False)

    out = pd.DataFrame({
        "term": model.params.index,
        "coef": model.params.values,
        "odds_ratio": np.exp(model.params.values),
        "p_value": model.pvalues.values,
    })
    return out


def estimate_weights(df_long: pd.DataFrame) -> pd.DataFrame:
    df = df_long.copy()

    # denominator model: treatment_t | past + tumor_state_t + baseline
    X_d = sm.add_constant(
        df[[
            "age",
            "Tumor_purity",
            "CD274",
            "proliferation_score",
            "stage_num",
            "prev_treatment",
            "tumor_state",
            "time",
        ]].astype(float),
        has_constant="add",
    )
    y = df["treatment"].astype(float)

    model_d = sm.Logit(y, X_d).fit(disp=False)
    p_d = model_d.predict(X_d)

    # numerator model: treatment_t | baseline + past treatment only
    X_n = sm.add_constant(
        df[[
            "age",
            "Tumor_purity",
            "CD274",
            "proliferation_score",
            "stage_num",
            "prev_treatment",
            "time",
        ]].astype(float),
        has_constant="add",
    )
    model_n = sm.Logit(y, X_n).fit(disp=False)
    p_n = model_n.predict(X_n)

    sw = np.where(
        df["treatment"] == 1,
        p_n / p_d,
        (1 - p_n) / (1 - p_d),
    )

    df["sw_increment"] = sw
    df["sw"] = df.groupby("patient_id")["sw_increment"].cumprod()

    lo = df["sw"].quantile(0.01)
    hi = df["sw"].quantile(0.99)
    df["sw_trunc"] = df["sw"].clip(lo, hi)

    return df


def fit_msm(df_long_w: pd.DataFrame) -> pd.DataFrame:
    """
    MSM on person-time:
    event ~ treatment + time
    weighted by stabilized weights
    """
    X = sm.add_constant(
        df_long_w[["treatment", "time"]].astype(float),
        has_constant="add",
    )
    X["time_sq"] = df_long_w["time"].astype(float) ** 2
    y = df_long_w["event"].astype(float)

    model = sm.GLM(
        y,
        X,
        family=sm.families.Binomial(),
        freq_weights=df_long_w["sw_trunc"],
    ).fit()

    out = pd.DataFrame({
        "term": model.params.index,
        "coef": model.params.values,
        "odds_ratio": np.exp(model.params.values),
        "p_value": model.pvalues.values,
    })
    return out


def summarize_weights(df_long_w: pd.DataFrame) -> pd.DataFrame:
    return df_long_w["sw_trunc"].describe(percentiles=[0.01, 0.05, 0.5, 0.95, 0.99]).to_frame("sw_trunc")


def main() -> None:
    baseline = load_luad_baseline()
    logger.info("Baseline LUAD sample shape: %s", baseline.shape)

    df_long = simulate_longitudinal_luad(baseline)
    logger.info("Synthetic longitudinal LUAD shape: %s", df_long.shape)

    df_patient = build_patient_level_outcome(df_long)

    logger.info("Event rate overall: %.3f", df_patient["event"].mean())
    logger.info("Event rate by cumulative treatment:\n%s", df_patient.groupby("cum_treatment")["event"].mean())

    naive = fit_naive_model(df_patient)
    df_long_w = estimate_weights(df_long)
    msm = fit_msm(df_long_w)
    w_summary = summarize_weights(df_long_w)

    print("\n=== NAIVE PATIENT-LEVEL MODEL ===")
    print(naive.to_string(index=False))

    print("\n=== MSM LONGITUDINAL MODEL ===")
    print(msm.to_string(index=False))

    print("\n=== WEIGHT DISTRIBUTION ===")
    print(w_summary.to_string())

    print("\n=== LONGITUDINAL SAMPLE ===")
    print(df_long_w.head(12).to_string(index=False))


if __name__ == "__main__":
    main()