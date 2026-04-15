from pathlib import Path
import logging
import pandas as pd

from lifelines import CoxPHFitter


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "luad_cd274_survival_v1_clean.parquet"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
TABLE_DIR = OUTPUT_DIR / "tables"


def ensure_dirs():
    TABLE_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    logger.info("Loading survival dataset...")
    df = pd.read_parquet(DATA_PATH)
    logger.info(f"Shape: {df.shape}")
    return df


def prepare_data(df):
    df_model = df.copy()

    # Centrage simple pour stabilité numérique
    df_model["Tumor_purity_centered"] = (
        df_model["Tumor_purity"] - df_model["Tumor_purity"].mean()
    )

    df_model["age_centered"] = df_model["age"] - df_model["age"].mean()

    # Nettoyage stage
    df_model["pathologic_stage"] = df_model["pathologic_stage"].astype("category")

    cols = [
        "overall_survival",
        "status",
        "CD274_expression",
        "Tumor_purity_centered",
        "age_centered",
        "pathologic_stage",
    ]

    df_model = df_model[cols].dropna().copy()
    return df_model


def run_cox_linear(df_model):
    cph = CoxPHFitter()

    formula = "CD274_expression + Tumor_purity_centered + age_centered + C(pathologic_stage)"
    cph.fit(
        df_model,
        duration_col="overall_survival",
        event_col="status",
        formula=formula,
    )

    logger.info("Linear Cox model fitted")
    cph.summary.to_csv(TABLE_DIR / "cox_linear_cd274_formula.csv")
    return cph


def run_cox_spline(df_model):
    cph = CoxPHFitter()

    # bs = B-splines ; df=4 est un bon point de départ
    formula = "bs(CD274_expression, df=4) + Tumor_purity_centered + age_centered + C(pathologic_stage)"
    cph.fit(
        df_model,
        duration_col="overall_survival",
        event_col="status",
        formula=formula,
    )

    logger.info("Spline Cox model fitted")
    cph.summary.to_csv(TABLE_DIR / "cox_spline_cd274_formula.csv")
    return cph


def compare_models(cph_linear, cph_spline):
    comparison = pd.DataFrame({
        "model": ["linear", "spline"],
        "partial_log_likelihood": [cph_linear.log_likelihood_, cph_spline.log_likelihood_],
        "partial_AIC": [cph_linear.AIC_partial_, cph_spline.AIC_partial_],
        "concordance": [cph_linear.concordance_index_, cph_spline.concordance_index_],
    })

    comparison.to_csv(TABLE_DIR / "cox_linear_vs_spline_comparison.csv", index=False)
    logger.info("\n%s", comparison)


def main():
    ensure_dirs()

    df = load_data()
    df_model = prepare_data(df)

    cph_linear = run_cox_linear(df_model)
    cph_spline = run_cox_spline(df_model)

    print("\n=== LINEAR MODEL ===")
    cph_linear.print_summary()

    print("\n=== SPLINE MODEL ===")
    cph_spline.print_summary()

    compare_models(cph_linear, cph_spline)

    logger.info("Spline survival analysis completed")


if __name__ == "__main__":
    main()