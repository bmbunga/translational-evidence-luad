from __future__ import annotations

from pathlib import Path
import logging
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "luad_proliferation_score_dataset.parquet"


def load_data() -> pd.DataFrame:
    logger.info("Loading proliferation dataset")
    df = pd.read_parquet(DATA_PATH)
    logger.info("Shape: %s", df.shape)
    return df


def run_km(df: pd.DataFrame):
    logger.info("Running Kaplan-Meier")

    high = df[df["proliferation_high"] == 1]
    low = df[df["proliferation_high"] == 0]

    res = logrank_test(
        high["overall_survival"],
        low["overall_survival"],
        event_observed_A=high["status"],
        event_observed_B=low["status"],
    )

    logger.info("Log-rank p-value: %.4e", res.p_value)


def run_cox_continuous(df: pd.DataFrame):
    logger.info("Running Cox (continuous score)")

    cph = CoxPHFitter()

    cols = [
        "overall_survival",
        "status",
        "proliferation_score",
        "Tumor_purity",
        "age",
    ]

    tmp = df[cols].dropna()

    cph.fit(tmp, duration_col="overall_survival", event_col="status")

    logger.info("\n%s", cph.summary)


def run_cox_adjusted(df: pd.DataFrame):
    logger.info("Running adjusted Cox model")

    df_model = pd.get_dummies(df, columns=["pathologic_stage"], drop_first=True)

    cols = [
        "overall_survival",
        "status",
        "proliferation_score",
        "Tumor_purity",
        "age",
    ] + [c for c in df_model.columns if c.startswith("pathologic_stage_")]

    tmp = df_model[cols].dropna()

    cph = CoxPHFitter()
    cph.fit(tmp, duration_col="overall_survival", event_col="status")

    logger.info("\n%s", cph.summary)


def compare_with_cd274(df: pd.DataFrame):
    logger.info("Comparing with CD274")

    cph = CoxPHFitter()

    cols = [
        "overall_survival",
        "status",
        "proliferation_score",
        "CD274",
        "Tumor_purity",
        "age",
    ]

    tmp = df[cols].dropna()

    cph.fit(tmp, duration_col="overall_survival", event_col="status")

    logger.info("\n%s", cph.summary)


def main():
    df = load_data()

    run_km(df)
    run_cox_continuous(df)
    run_cox_adjusted(df)
    compare_with_cd274(df)

    logger.info("Proliferation survival analysis completed")


if __name__ == "__main__":
    main()