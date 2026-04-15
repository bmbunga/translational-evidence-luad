from __future__ import annotations

from pathlib import Path
import logging
import pandas as pd
import gseapy as gp


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_PATH = PROJECT_ROOT / "outputs" / "tables" / "gene_survival_screen.csv"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
TABLE_DIR = OUTPUT_DIR / "tables"
REPORT_DIR = OUTPUT_DIR / "reports"


def ensure_dirs() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)


def load_gene_screen() -> pd.DataFrame:
    logger.info("Loading gene survival screen: %s", INPUT_PATH)
    df = pd.read_csv(INPUT_PATH)
    logger.info("Shape: %s", df.shape)
    return df


def build_gene_lists(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    sig = df[df["p_adj_fdr"] < 0.05].copy()

    risk_genes = (
        sig[sig["hazard_ratio"] > 1]["gene"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    protective_genes = (
        sig[sig["hazard_ratio"] < 1]["gene"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    logger.info("Risk genes: %d", len(risk_genes))
    logger.info("Protective genes: %d", len(protective_genes))

    return risk_genes, protective_genes


def run_enrichr(gene_list: list[str], label: str) -> pd.DataFrame:
    if len(gene_list) == 0:
        logger.warning("No genes found for %s", label)
        return pd.DataFrame()

    logger.info("Running GO enrichment for %s", label)

    enr = gp.enrichr(
        gene_list=gene_list,
        gene_sets=[
            "GO_Biological_Process_2023",
            "GO_Molecular_Function_2023",
            "GO_Cellular_Component_2023",
        ],
        organism="human",
        outdir=None,
    )

    res = enr.results.copy()
    res["gene_set_group"] = label
    return res


def save_outputs(risk_res: pd.DataFrame, prot_res: pd.DataFrame) -> None:
    if not risk_res.empty:
        risk_res.to_csv(TABLE_DIR / "go_enrichment_risk_genes.csv", index=False)
        risk_res.head(30).to_csv(TABLE_DIR / "go_enrichment_risk_genes_top30.csv", index=False)

    if not prot_res.empty:
        prot_res.to_csv(TABLE_DIR / "go_enrichment_protective_genes.csv", index=False)
        prot_res.head(30).to_csv(TABLE_DIR / "go_enrichment_protective_genes_top30.csv", index=False)

    logger.info("GO enrichment results saved")


def write_summary(risk_genes: list[str], protective_genes: list[str]) -> None:
    summary = f"""# GO Enrichment Summary

## Input gene lists
- Risk genes (HR > 1, FDR < 0.05): {len(risk_genes)}
- Protective genes (HR < 1, FDR < 0.05): {len(protective_genes)}

## Notes
Risk genes represent transcripts whose higher expression is associated with increased hazard.
Protective genes represent transcripts whose higher expression is associated with reduced hazard.

Interpretation should focus on pathway-level biological programs rather than isolated genes.
"""
    with open(REPORT_DIR / "go_enrichment_summary.md", "w") as f:
        f.write(summary)


def main() -> None:
    ensure_dirs()

    df = load_gene_screen()
    risk_genes, protective_genes = build_gene_lists(df)

    risk_res = run_enrichr(risk_genes, "risk")
    prot_res = run_enrichr(protective_genes, "protective")

    save_outputs(risk_res, prot_res)
    write_summary(risk_genes, protective_genes)

    if not risk_res.empty:
        logger.info("Top risk GO terms:\n%s", risk_res[["Gene_set", "Term", "Adjusted P-value"]].head(10).to_string(index=False))

    if not prot_res.empty:
        logger.info("Top protective GO terms:\n%s", prot_res[["Gene_set", "Term", "Adjusted P-value"]].head(10).to_string(index=False))

    logger.info("GO enrichment completed successfully")


if __name__ == "__main__":
    main()