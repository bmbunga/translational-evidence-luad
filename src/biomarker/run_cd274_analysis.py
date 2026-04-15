from pathlib import Path
import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import statsmodels.api as sm
from scipy.stats import ttest_ind, chi2_contingency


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
    logger.info("Loading dataset...")

    candidates = [
        PROJECT_ROOT / "data" / "processed" / "luad_cd274_survival_v1_clean.parquet",
        PROJECT_ROOT / "data" / "processed" / "luad_cd274_survival_v1_clean.pkl",
        PROJECT_ROOT / "data" / "processed" / "luad_cd274_survival_v1_clean.csv",
        PROJECT_ROOT / "data" / "interim" / "luad_cd274_clinical_merged_raw.parquet",
        PROJECT_ROOT / "data" / "interim" / "luad_cd274_clinical_merged_raw.pkl",
        PROJECT_ROOT / "data" / "interim" / "luad_cd274_clinical_merged_raw.csv",
    ]

    for path in candidates:
        if path.exists():
            logger.info(f"Using dataset: {path}")
            if path.suffix == ".parquet":
                df = pd.read_parquet(path)
            elif path.suffix == ".pkl":
                df = pd.read_pickle(path)
            elif path.suffix == ".csv":
                df = pd.read_csv(path)
            else:
                raise ValueError(f"Unsupported format: {path.suffix}")

            logger.info(f"Shape: {df.shape}")
            return df

    raise FileNotFoundError("No suitable dataset found.")
#def load_data():
    #logger.info("Loading dataset...")
    #df = pd.read_parquet(DATA_PATH)
    #logger.info(f"Shape: {df.shape}")
    #return df


def plot_distribution(df):
    plt.figure()
    sns.histplot(df["CD274_expression"], kde=True)
    plt.title("CD274 distribution")
    plt.savefig(FIG_DIR / "cd274_distribution.png")
    plt.close()


def plot_purity(df):
    plt.figure()
    sns.boxplot(x="PDL1_high", y="Tumor_purity", data=df)
    plt.title("Tumor purity vs PDL1")
    plt.savefig(FIG_DIR / "purity_vs_pdl1.png")
    plt.close()


def run_ttest(df):
    g0 = df[df["PDL1_high"] == 0]["Tumor_purity"]
    g1 = df[df["PDL1_high"] == 1]["Tumor_purity"]

    stat, p = ttest_ind(g0, g1, nan_policy="omit")

    logger.info(f"T-test: stat={stat:.3f}, p={p:.3e}")

    return {"stat": stat, "p": p}


def run_chi2(df):
    table = pd.crosstab(df["PDL1_high"], df["pathologic_stage"])

    stat, p, _, _ = chi2_contingency(table)

    logger.info(f"Chi2: stat={stat:.3f}, p={p:.3e}")

    return {"stat": stat, "p": p}


def run_logistic(df):
    df_model = pd.get_dummies(df, columns=["pathologic_stage"], drop_first=True)

    features = ["Tumor_purity", "age"] + [
        c for c in df_model.columns if c.startswith("pathologic_stage_")
    ]

    X = df_model[features].copy().astype(float)
    y = df_model["PDL1_high"]

    X = sm.add_constant(X)

    model = sm.Logit(y, X)
    result = model.fit()

    logger.info(result.summary())

    odds = np.exp(result.params)

    odds.to_csv(TABLE_DIR / "logistic_odds_ratios.csv")

    return result


def main():
    ensure_dirs()

    df = load_data()

    plot_distribution(df)
    plot_purity(df)

    ttest_res = run_ttest(df)
    chi2_res = run_chi2(df)

    run_logistic(df)

    pd.DataFrame([ttest_res]).to_csv(TABLE_DIR / "ttest.csv", index=False)
    pd.DataFrame([chi2_res]).to_csv(TABLE_DIR / "chi2.csv", index=False)

    logger.info("Biomarker analysis completed")


if __name__ == "__main__":
    main()