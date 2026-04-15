from pathlib import Path
import logging
import numpy as np
import pandas as pd

from lifelines import CoxPHFitter

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "luad_cd274_survival_v1_clean.parquet"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"


def load_data():
    return pd.read_parquet(DATA_PATH)


def prepare_data(df):
    df_model = df.copy()

    df_model["Tumor_purity_centered"] = (
        df_model["Tumor_purity"] - df_model["Tumor_purity"].mean()
    )
    df_model["age_centered"] = df_model["age"] - df_model["age"].mean()
    df_model["CD274_z"] = (
        df_model["CD274_expression"] - df_model["CD274_expression"].mean()
    ) / df_model["CD274_expression"].std()

    df_model["pathologic_stage"] = df_model["pathologic_stage"].astype("category")

    return df_model.dropna().copy()


def fit_and_save(df_model, formula, output_name):
    cph = CoxPHFitter()
    cph.fit(
        df_model,
        duration_col="overall_survival",
        event_col="status",
        formula=formula,
    )
    cph.print_summary()
    cph.summary.to_csv(TABLE_DIR / output_name, index=True)
    return cph


def main():
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()
    df_model = prepare_data(df)

    print("\n=== Interaction: CD274 × Tumor_purity ===")
    fit_and_save(
        df_model,
        "CD274_z + Tumor_purity_centered + CD274_z:Tumor_purity_centered + age_centered + C(pathologic_stage)",
        "cox_interaction_cd274_purity.csv",
    )

    print("\n=== Interaction: CD274 × Stage ===")
    fit_and_save(
        df_model,
        "CD274_z * C(pathologic_stage) + Tumor_purity_centered + age_centered",
        "cox_interaction_cd274_stage.csv",
    )

    logger.info("Interaction biology analysis completed")


if __name__ == "__main__":
    main()