from pathlib import Path
import logging
import numpy as np
import pandas as pd

from lifelines import CoxPHFitter

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "luad_cd274_survival_v1_clean.parquet"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
TABLE_DIR = OUTPUT_DIR / "tables"


def load_data():
    return pd.read_parquet(DATA_PATH)


def prepare_data(df):
    df_model = df.copy()

    df_model["CD274_z"] = (
        df_model["CD274_expression"] - df_model["CD274_expression"].mean()
    ) / df_model["CD274_expression"].std()

    df_model["Tumor_purity_centered"] = (
        df_model["Tumor_purity"] - df_model["Tumor_purity"].mean()
    )

    df_model["age_centered"] = df_model["age"] - df_model["age"].mean()

    df_model["log_time"] = np.log(df_model["overall_survival"].clip(lower=1.0))

    df_model["CD274_log_time"] = df_model["CD274_z"] * df_model["log_time"]

    df_model["pathologic_stage"] = df_model["pathologic_stage"].astype("category")

    cols = [
        "overall_survival",
        "status",
        "CD274_z",
        "CD274_log_time",
        "Tumor_purity_centered",
        "age_centered",
        "pathologic_stage",
    ]

    return df_model[cols].dropna().copy()


def run_model(df_model):
    cph = CoxPHFitter()

    formula = "CD274_z + CD274_log_time + Tumor_purity_centered + age_centered + C(pathologic_stage)"
    cph.fit(
        df_model,
        duration_col="overall_survival",
        event_col="status",
        formula=formula,
    )

    cph.print_summary()
    cph.summary.to_csv(TABLE_DIR / "cox_time_dependent_cd274.csv")


def main():
    df = load_data()
    df_model = prepare_data(df)
    run_model(df_model)
    logger.info("Time-dependent survival analysis completed")


if __name__ == "__main__":
    main()