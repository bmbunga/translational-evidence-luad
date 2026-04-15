from pathlib import Path
import logging
from arviz import summary
from arviz import summary
import pandas as pd
import matplotlib.pyplot as plt

from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "luad_cd274_survival_v1_clean.parquet"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"


def ensure_dirs():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    logger.info("Loading survival dataset...")
    df = pd.read_parquet(DATA_PATH)
    logger.info(f"Shape: {df.shape}")
    return df


def run_kaplan_meier(df):
    kmf = KaplanMeierFitter()

    plt.figure(figsize=(8,6))

    for group in [0, 1]:
        mask = df["PDL1_high"] == group

        kmf.fit(
            durations=df[mask]["overall_survival"],
            event_observed=df[mask]["status"],
            label=f"PDL1_{group}"
        )

        kmf.plot_survival_function()

    plt.title("Kaplan-Meier Survival (PD-L1)")
    plt.xlabel("Time")
    plt.ylabel("Survival probability")

    plt.savefig(FIG_DIR / "kaplan_meier_pdl1.png")
    plt.close()


def run_logrank(df):
    g0 = df[df["PDL1_high"] == 0]
    g1 = df[df["PDL1_high"] == 1]

    result = logrank_test(
        g0["overall_survival"],
        g1["overall_survival"],
        event_observed_A=g0["status"],
        event_observed_B=g1["status"]
    )

    logger.info(f"Log-rank p-value: {result.p_value:.4f}")

    pd.DataFrame({
        "statistic": [result.test_statistic],
        "p_value": [result.p_value]
    }).to_csv(TABLE_DIR / "logrank.csv", index=False)


def run_cox(df):
    df_model = pd.get_dummies(df, columns=["pathologic_stage"], drop_first=True)

    df_model["Tumor_purity_centered"] = (
        df_model["Tumor_purity"] - df_model["Tumor_purity"].mean()
    )

    df_model["PDL1_purity_interaction"] = (
        df_model["PDL1_high"] * df_model["Tumor_purity_centered"]
    )

    cols = [
        "overall_survival",
        "status",
        "PDL1_high",
        "Tumor_purity_centered",
        "PDL1_purity_interaction",
        "age",
    ] + [c for c in df_model.columns if c.startswith("pathologic_stage_")]

    df_model = df_model[cols].dropna()

    cph = CoxPHFitter()
    cph.fit(df_model, duration_col="overall_survival", event_col="status")

    cph.print_summary()
    cph.summary.to_csv(TABLE_DIR / "cox_summary_with_interaction.csv")
#def run_cox(df):
    #df_model = pd.get_dummies(df, columns=["pathologic_stage"], drop_first=True)

    #cols = [
        #"overall_survival",
        #"status",
        #"PDL1_high",
        #"Tumor_purity",
        #"age"
    #] + [c for c in df_model.columns if c.startswith("pathologic_stage_")]

    
    #df_model = df_model[cols].dropna()

    #cph = CoxPHFitter()
    #cph.fit(df_model, duration_col="overall_survival", event_col="status")

    #cph.print_summary()

    #summary = cph.summary
    #summary.to_csv(TABLE_DIR / "cox_summary.csv")


def main():
    ensure_dirs()

    df = load_data()

    run_kaplan_meier(df)
    run_logrank(df)
    run_cox(df)

    logger.info("Survival analysis completed")


if __name__ == "__main__":
    main()