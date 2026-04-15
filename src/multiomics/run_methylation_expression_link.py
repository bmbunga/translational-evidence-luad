from __future__ import annotations

from pathlib import Path
import logging
import pandas as pd
from scipy.stats import spearmanr, pearsonr
import matplotlib.pyplot as plt


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RNA_PATH = PROJECT_ROOT / "data" / "processed" / "luad_rna_patient_matrix.parquet"
METH_PATH = PROJECT_ROOT / "data" / "processed" / "luad_methylation_patient_matrix.parquet"
PROLIF_GENES_PATH = PROJECT_ROOT / "outputs" / "tables" / "proliferation_score_genes.csv"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
TABLE_DIR = OUTPUT_DIR / "tables"
FIG_DIR = OUTPUT_DIR / "figures"


def ensure_dirs() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)


def normalize_patient_id(series: pd.Series) -> pd.Series:
    return series.astype(str).str.replace(".", "-", regex=False)


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    logger.info("Loading RNA matrix")
    rna = pd.read_parquet(RNA_PATH)

    logger.info("Loading methylation matrix")
    meth = pd.read_parquet(METH_PATH)

    logger.info("Loading proliferation gene list")
    genes = pd.read_csv(PROLIF_GENES_PATH)["gene"].dropna().astype(str).tolist()

    rna["patient_id"] = normalize_patient_id(rna["patient_id"])
    meth["patient_id"] = normalize_patient_id(meth["patient_id"])

    logger.info("RNA shape: %s", rna.shape)
    logger.info("Methylation shape: %s", meth.shape)

    return rna, meth, genes


def merge_rna_methylation(rna: pd.DataFrame, meth: pd.DataFrame) -> pd.DataFrame:
    keep_rna = ["patient_id", "CD274"] + [g for g in rna.columns if g in ["overall_survival", "status", "age", "Tumor_purity", "pathologic_stage"]]
    keep_meth = ["patient_id", "CD274"] if "CD274" in meth.columns else ["patient_id"]

    # We will later subset additional genes only if present
    rna_sub = rna.copy()
    meth_sub = meth.copy()

    merged = pd.merge(rna_sub, meth_sub, on="patient_id", how="inner", suffixes=("_expr", "_meth"))
    logger.info("Merged multi-omics shape: %s", merged.shape)
    return merged


def test_single_gene_link(df: pd.DataFrame, gene: str) -> dict | None:
    expr_col = f"{gene}_expr"
    meth_col = f"{gene}_meth"

    if expr_col not in df.columns or meth_col not in df.columns:
        logger.warning("Missing %s in merged dataset", gene)
        return None

    tmp = df[[expr_col, meth_col]].dropna()
    if tmp.shape[0] < 30:
        logger.warning("Too few observations for %s", gene)
        return None

    spear_r, spear_p = spearmanr(tmp[meth_col], tmp[expr_col])
    pear_r, pear_p = pearsonr(tmp[meth_col], tmp[expr_col])

    return {
        "gene": gene,
        "n": tmp.shape[0],
        "spearman_r": spear_r,
        "spearman_p": spear_p,
        "pearson_r": pear_r,
        "pearson_p": pear_p,
    }


def run_gene_panel_links(df: pd.DataFrame, genes: list[str]) -> pd.DataFrame:
    results = []

    # always include CD274
    panel = ["CD274"] + genes
    panel = list(dict.fromkeys(panel))  # unique, preserve order

    for gene in panel:
        res = test_single_gene_link(df, gene)
        if res is not None:
            results.append(res)

    out = pd.DataFrame(results).sort_values("spearman_p")
    return out


def build_panel_scores(df: pd.DataFrame, genes: list[str]) -> pd.DataFrame:
    expr_cols = [f"{g}_expr" for g in genes if f"{g}_expr" in df.columns]
    meth_cols = [f"{g}_meth" for g in genes if f"{g}_meth" in df.columns]

    tmp = df.copy()

    if len(expr_cols) == 0 or len(meth_cols) == 0:
        raise RuntimeError("No overlapping proliferation genes found in both RNA and methylation matrices.")

    expr_z = tmp[expr_cols].apply(lambda s: (s - s.mean()) / s.std() if s.std() != 0 else 0.0)
    meth_z = tmp[meth_cols].apply(lambda s: (s - s.mean()) / s.std() if s.std() != 0 else 0.0)

    tmp["proliferation_expr_score"] = expr_z.mean(axis=1)
    tmp["proliferation_meth_score"] = meth_z.mean(axis=1)

    score_df = tmp[["patient_id", "proliferation_expr_score", "proliferation_meth_score"]].dropna()

    spear_r, spear_p = spearmanr(score_df["proliferation_meth_score"], score_df["proliferation_expr_score"])
    pear_r, pear_p = pearsonr(score_df["proliferation_meth_score"], score_df["proliferation_expr_score"])

    summary = pd.DataFrame([{
        "n": score_df.shape[0],
        "spearman_r": spear_r,
        "spearman_p": spear_p,
        "pearson_r": pear_r,
        "pearson_p": pear_p,
    }])

    return score_df, summary


def plot_cd274(df: pd.DataFrame) -> None:
    expr_col = "CD274_expr"
    meth_col = "CD274_meth"

    if expr_col not in df.columns or meth_col not in df.columns:
        logger.warning("CD274 not available for plotting")
        return

    tmp = df[[expr_col, meth_col]].dropna()

    plt.figure(figsize=(6, 5))
    plt.scatter(tmp[meth_col], tmp[expr_col], alpha=0.6)
    plt.xlabel("CD274 methylation")
    plt.ylabel("CD274 expression")
    plt.title("CD274 methylation vs expression")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "cd274_methylation_vs_expression.png", dpi=300)
    plt.close()


def main() -> None:
    ensure_dirs()

    rna, meth, genes = load_inputs()
    merged = merge_rna_methylation(rna, meth)

    gene_links = run_gene_panel_links(merged, genes)
    gene_links.to_csv(TABLE_DIR / "methylation_expression_gene_links.csv", index=False)

    score_df, score_summary = build_panel_scores(merged, genes)
    score_df.to_csv(TABLE_DIR / "proliferation_expr_meth_scores.csv", index=False)
    score_summary.to_csv(TABLE_DIR / "proliferation_expr_meth_score_correlation.csv", index=False)

    plot_cd274(merged)

    logger.info("Top methylation-expression links:\n%s", gene_links.head(10).to_string(index=False))
    logger.info("Panel score correlation:\n%s", score_summary.to_string(index=False))
    logger.info("Methylation-expression analysis completed successfully")


if __name__ == "__main__":
    main()