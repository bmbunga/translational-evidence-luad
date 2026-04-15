from pathlib import Path
import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from lifelines import CoxPHFitter

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "luad_cd274_survival_v1_clean.parquet"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"


def load_data():
    df = pd.read_parquet(DATA_PATH)
    return df


def prepare_data(df):
    df_model = df.copy()

    df_model["Tumor_purity_centered"] = (
        df_model["Tumor_purity"] - df_model["Tumor_purity"].mean()
    )
    df_model["age_centered"] = (
        df_model["age"] - df_model["age"].mean()
    )

    df_model["pathologic_stage"] = df_model["pathologic_stage"].astype("category")

    cols = [
        "overall_survival",
        "status",
        "CD274_expression",
        "Tumor_purity_centered",
        "age_centered",
        "pathologic_stage",
    ]

    return df_model[cols].dropna()


def fit_spline_model(df_model):
    cph = CoxPHFitter()

    formula = "bs(CD274_expression, df=4) + Tumor_purity_centered + age_centered + C(pathologic_stage)"

    cph.fit(
        df_model,
        duration_col="overall_survival",
        event_col="status",
        formula=formula
    )

    return cph


def plot_effect(cph, df_model):
    x = np.linspace(
        df_model["CD274_expression"].min(),
        df_model["CD274_expression"].max(),
        200
    )

    ref_stage = df_model["pathologic_stage"].mode()[0]

    pred_df = pd.DataFrame({
        "CD274_expression": x,
        "Tumor_purity_centered": 0,
        "age_centered": 0,
        "pathologic_stage": ref_stage
    })

    pred = cph.predict_partial_hazard(pred_df)

    # normalisation
    ref_val = df_model["CD274_expression"].median()

    ref_df = pd.DataFrame({
        "CD274_expression": [ref_val],
        "Tumor_purity_centered": [0],
        "age_centered": [0],
        "pathologic_stage": [ref_stage]
    })

    ref_pred = float(cph.predict_partial_hazard(ref_df))

    hr = pred / ref_pred

    plt.figure(figsize=(8,6))
    plt.plot(x, hr)
    plt.axhline(1, linestyle="--")
    plt.axvline(ref_val, linestyle=":")
    plt.xlabel("CD274 expression")
    plt.ylabel("Relative hazard")
    plt.title("Spline effect of CD274 on survival")

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIG_DIR / "cd274_spline_effect.png", dpi=300)
    plt.close()

    logger.info("Spline plot saved")


def main():
    df = load_data()
    df_model = prepare_data(df)
    cph = fit_spline_model(df_model)
    plot_effect(cph, df_model)


if __name__ == "__main__":
    main()