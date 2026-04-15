from __future__ import annotations

from pathlib import Path
import logging
import pandas as pd
import numpy as np


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MATRIX_PATH = PROJECT_ROOT / "data" / "processed" / "luad_rna_patient_matrix.parquet"
GENE_SCREEN_PATH = PROJECT_ROOT / "outputs" / "tables" / "gene_survival_screen.csv"

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    logger.info("Loading RNA patient matrix")
    df = pd.read_parquet(MATRIX_PATH)

    logger.info("Loading gene survival screen")
    gs = pd.read_csv(GENE_SCREEN_PATH)

    return df, gs


def select_proliferation_genes(gs: pd.DataFrame, top_n: int = 20) -> list[str]:
    """
    V1 strategy:
    - keep FDR-significant risk genes
    - sort by p-value
    - take top_n
    """
    risk = gs[
        (gs["p_adj_fdr"] < 0.05) &
        (gs["hazard_ratio"] > 1)
    ].copy()

    risk = risk.sort_values("p_value").head(top_n)
    genes = risk["gene"].dropna().astype(str).unique().tolist()

    logger.info("Selected %d proliferation-risk genes", len(genes))
    logger.info("Genes: %s", genes)
    return genes


def check_gene_availability(df: pd.DataFrame, genes: list[str]) -> list[str]:
    available = [g for g in genes if g in df.columns]
    missing = [g for g in genes if g not in df.columns]

    if missing:
        logger.warning("Missing genes not found in matrix: %s", missing)

    logger.info("Available genes used for score: %d", len(available))
    return available


def zscore_columns(df: pd.DataFrame, genes: list[str]) -> pd.DataFrame:
    out = df[genes].copy()
    for g in genes:
        sd = out[g].std()
        if pd.isna(sd) or sd == 0:
            out[g] = 0.0
        else:
            out[g] = (out[g] - out[g].mean()) / sd
    return out


def build_score_dataset(df: pd.DataFrame, genes: list[str]) -> pd.DataFrame:
    meta_cols = [
        "patient_id",
        "sample_id",
        "overall_survival",
        "status",
        "Tumor_purity",
        "pathologic_stage",
        "pathology_T_stage",
        "pathology_N_stage",
        "age",
        "CD274",
    ]

    meta_cols = [c for c in meta_cols if c in df.columns]

    zmat = zscore_columns(df, genes)
    score = zmat.mean(axis=1)

    out = df[meta_cols].copy()
    out["proliferation_score"] = score

    # optional dichotomized version for KM display
    threshold = out["proliferation_score"].quantile(0.75)
    out["proliferation_high"] = (out["proliferation_score"] > threshold).astype(int)

    return out


def save_outputs(score_df: pd.DataFrame, genes: list[str]) -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    score_df.to_csv(PROCESSED_DIR / "luad_proliferation_score_dataset.csv", index=False)
    score_df.to_parquet(PROCESSED_DIR / "luad_proliferation_score_dataset.parquet", index=False)
    score_df.to_pickle(PROCESSED_DIR / "luad_proliferation_score_dataset.pkl")

    pd.DataFrame({"gene": genes}).to_csv(
        TABLE_DIR / "proliferation_score_genes.csv",
        index=False
    )

    logger.info("Saved proliferation score datasets and gene list")


def main() -> None:
    df, gs = load_inputs()
    genes = select_proliferation_genes(gs, top_n=20)
    genes = check_gene_availability(df, genes)

    if len(genes) < 3:
        raise RuntimeError("Too few genes available to build a meaningful proliferation score.")

    score_df = build_score_dataset(df, genes)
    save_outputs(score_df, genes)

    logger.info("Proliferation score pipeline completed successfully")
    logger.info("\n%s", score_df[[
        "patient_id", "proliferation_score", "proliferation_high"
    ]].head().to_string(index=False))


if __name__ == "__main__":
    main()