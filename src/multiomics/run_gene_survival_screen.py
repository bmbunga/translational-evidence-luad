from __future__ import annotations

from pathlib import Path
import logging
import warnings

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.exceptions import ConvergenceError
from statsmodels.stats.multitest import multipletests


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "luad_rna_patient_matrix.parquet"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
TABLE_DIR = OUTPUT_DIR / "tables"

# Colonnes non-gènes à exclure
NON_GENE_COLS = {
    "patient_id",
    "sample_id",
    "overall_survival",
    "status",
    "Tumor_purity",
    "pathologic_stage",
    "pathology_T_stage",
    "pathology_N_stage",
    "age",
}


def ensure_dirs() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)


def load_data() -> pd.DataFrame:
    logger.info("Loading RNA patient matrix: %s", DATA_PATH)
    df = pd.read_parquet(DATA_PATH)
    logger.info("Shape: %s", df.shape)
    return df


def get_gene_columns(df: pd.DataFrame) -> list[str]:
    gene_cols = [c for c in df.columns if c not in NON_GENE_COLS]
    logger.info("Detected %d candidate gene columns", len(gene_cols))
    return gene_cols


def fit_univariate_cox(df: pd.DataFrame, gene: str) -> dict | None:
    tmp = df[["overall_survival", "status", gene]].copy()
    tmp = tmp.dropna()

    # sécurité minimale
    if tmp.shape[0] < 50:
        return None

    # si variance quasi nulle, on skip
    if tmp[gene].nunique() < 5:
        return None

    try:
        cph = CoxPHFitter()
        cph.fit(
            tmp,
            duration_col="overall_survival",
            event_col="status",
            formula=gene,
        )

        row = cph.summary.loc[gene]

        return {
            "gene": gene,
            "n": tmp.shape[0],
            "coef": row["coef"],
            "hazard_ratio": row["exp(coef)"],
            "se": row["se(coef)"],
            "coef_lower_95": row["coef lower 95%"],
            "coef_upper_95": row["coef upper 95%"],
            "hr_lower_95": row["exp(coef) lower 95%"],
            "hr_upper_95": row["exp(coef) upper 95%"],
            "z": row["z"],
            "p_value": row["p"],
            "concordance": cph.concordance_index_,
            "log_likelihood": cph.log_likelihood_,
        }

    except (ConvergenceError, ValueError, np.linalg.LinAlgError):
        return None
    except Exception:
        return None


def run_screen(df: pd.DataFrame, gene_cols: list[str]) -> pd.DataFrame:
    results = []

    for i, gene in enumerate(gene_cols, start=1):
        if i % 500 == 0:
            logger.info("Processed %d / %d genes", i, len(gene_cols))

        res = fit_univariate_cox(df, gene)
        if res is not None:
            results.append(res)

    out = pd.DataFrame(results)

    if out.empty:
        raise RuntimeError("No valid gene-level Cox results were produced.")

    logger.info("Successful fits: %d", out.shape[0])

    # FDR correction
    rejected, p_adj, _, _ = multipletests(out["p_value"], method="fdr_bh")
    out["p_adj_fdr"] = p_adj
    out["significant_fdr_05"] = rejected

    # Tri principal
    out = out.sort_values(["p_value", "p_adj_fdr"]).reset_index(drop=True)

    return out


def save_outputs(results: pd.DataFrame) -> None:
    full_csv = TABLE_DIR / "gene_survival_screen.csv"
    top_csv = TABLE_DIR / "gene_survival_screen_top100.csv"
    sig_csv = TABLE_DIR / "gene_survival_screen_fdr05.csv"

    results.to_csv(full_csv, index=False)
    results.head(100).to_csv(top_csv, index=False)
    results[results["significant_fdr_05"]].to_csv(sig_csv, index=False)

    logger.info("Saved full results to %s", full_csv)
    logger.info("Saved top 100 results to %s", top_csv)
    logger.info("Saved FDR<0.05 results to %s", sig_csv)


def main() -> None:
    ensure_dirs()

    df = load_data()
    gene_cols = get_gene_columns(df)
    results = run_screen(df, gene_cols)
    save_outputs(results)

    logger.info("Top 10 genes by raw p-value:")
    logger.info("\n%s", results.head(10).to_string(index=False))

    logger.info("Gene survival screen completed successfully")


if __name__ == "__main__":
    main()