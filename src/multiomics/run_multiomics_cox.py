from __future__ import annotations

from pathlib import Path
import logging
import pandas as pd
from lifelines import CoxPHFitter


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SCORE_PATH = PROJECT_ROOT / "outputs" / "tables" / "proliferation_expr_meth_scores.csv"
RNA_PATH = PROJECT_ROOT / "data" / "processed" / "luad_proliferation_score_dataset.parquet"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
TABLE_DIR = OUTPUT_DIR / "tables"


def ensure_dirs() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)


def normalize_patient_id(series: pd.Series) -> pd.Series:
    return series.astype(str).str.replace(".", "-", regex=False)


def load_data() -> pd.DataFrame:
    logger.info("Loading RNA proliferation dataset")
    rna = pd.read_parquet(RNA_PATH)

    logger.info("Loading multi-omics score table")
    scores = pd.read_csv(SCORE_PATH)

    rna["patient_id"] = normalize_patient_id(rna["patient_id"])
    scores["patient_id"] = normalize_patient_id(scores["patient_id"])

    df = pd.merge(rna, scores, on="patient_id", how="inner")
    logger.info("Merged multi-omics dataset shape: %s", df.shape)

    return df


def fit_model(df: pd.DataFrame, cols: list[str], model_name: str) -> dict:
    tmp = df[cols].dropna().copy()

    # stage dummies if present
    if "pathologic_stage" in tmp.columns:
        tmp = pd.get_dummies(tmp, columns=["pathologic_stage"], drop_first=True)

    cph = CoxPHFitter()
    cph.fit(tmp, duration_col="overall_survival", event_col="status")

    summary = cph.summary.copy()
    summary["term"] = summary.index
    summary.to_csv(TABLE_DIR / f"{model_name}_summary.csv", index=False)

    return {
        "name": model_name,
        "model": cph,
        "summary": summary,
        "loglik": cph.log_likelihood_,
        "aic": cph.AIC_partial_,
        "concordance": cph.concordance_index_,
        "n_params": summary.shape[0],
    }


def compare_models(results: list[dict]) -> pd.DataFrame:
    rows = []
    for r in results:
        rows.append({
            "model_name": r["name"],
            "partial_log_likelihood": r["loglik"],
            "partial_AIC": r["aic"],
            "concordance": r["concordance"],
            "n_params": r["n_params"],
        })
    out = pd.DataFrame(rows).sort_values("partial_AIC")
    out.to_csv(TABLE_DIR / "multiomics_cox_model_comparison.csv", index=False)
    return out


def main() -> None:
    ensure_dirs()
    df = load_data()

    base_clinical = [
        "overall_survival",
        "status",
        "Tumor_purity",
        "age",
        "pathologic_stage",
    ]

    models = []

    # A: RNA proliferation only
    cols_a = base_clinical + ["proliferation_score"]
    models.append(fit_model(df, cols_a, "cox_rna_proliferation"))

    # B: Methylation score only
    cols_b = base_clinical + ["proliferation_meth_score"]
    models.append(fit_model(df, cols_b, "cox_methylation_proliferation"))

    # C: RNA + methylation
    cols_c = base_clinical + ["proliferation_score", "proliferation_meth_score"]
    models.append(fit_model(df, cols_c, "cox_rna_plus_methylation"))

    # D: RNA + methylation + CD274
    cols_d = base_clinical + ["proliferation_score", "proliferation_meth_score", "CD274"]
    models.append(fit_model(df, cols_d, "cox_rna_plus_methylation_plus_cd274"))

    comparison = compare_models(models)

    logger.info("Model comparison:\n%s", comparison.to_string(index=False))

    for r in models:
        logger.info("\n=== %s ===\n%s", r["name"], r["summary"].to_string(index=False))

    logger.info("Multi-omics Cox analysis completed successfully")


if __name__ == "__main__":
    main()