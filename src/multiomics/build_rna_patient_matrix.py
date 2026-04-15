from __future__ import annotations

from pathlib import Path
import gc
import logging
import pandas as pd


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RNA_PATH = PROJECT_ROOT / "data" / "raw" / "rna_seq" / "Human__TCGA_LUAD__UNC__RNAseq__HiSeq_RNA__01_28_2016__BI__Gene__Firehose_RSEM_log2.cct"
CLIN_PATH = PROJECT_ROOT / "data" / "raw" / "clinical" / "Human__TCGA_LUAD__MS__Clinical__Clinical__01_28_2016__BI__Clinical__Firehose.tsi"

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"


def ensure_dirs() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)


def to_patient_id(sample_id: str) -> str:
    return str(sample_id).replace(".", "-")


def load_rna_matrix(rna_path: Path) -> pd.DataFrame:
    logger.info("Loading RNA-seq matrix: %s", rna_path)
    rna = pd.read_csv(rna_path, sep="\t", header=0)

    if "attrib_name" in rna.columns:
        rna = rna.rename(columns={"attrib_name": "gene"})
    else:
        rna = rna.rename(columns={rna.columns[0]: "gene"})

    logger.info("Raw RNA shape: %s", rna.shape)
    return rna


def clean_rna_matrix(rna: pd.DataFrame) -> pd.DataFrame:
    logger.info("Cleaning RNA matrix")

    # Drop duplicated genes if any, keep first
    if rna["gene"].duplicated().any():
        n_dup = int(rna["gene"].duplicated().sum())
        logger.warning("Found %s duplicated gene symbols; keeping first occurrence", n_dup)
        rna = rna.drop_duplicates(subset="gene", keep="first").copy()

    # Ensure numeric values for expression columns
    expr_cols = [c for c in rna.columns if c != "gene"]
    rna[expr_cols] = rna[expr_cols].apply(pd.to_numeric, errors="coerce")

    logger.info("RNA shape after cleaning: %s", rna.shape)
    return rna


def transpose_rna_to_patient_level(rna: pd.DataFrame) -> pd.DataFrame:
    logger.info("Transposing RNA matrix to patient x genes")

    rna_t = rna.set_index("gene").T.reset_index()
    rna_t = rna_t.rename(columns={"index": "sample_id"})
    rna_t["patient_id"] = rna_t["sample_id"].apply(to_patient_id)

    # Put patient/sample identifiers first
    gene_cols = [c for c in rna_t.columns if c not in ["sample_id", "patient_id"]]
    rna_t = rna_t[["patient_id", "sample_id"] + gene_cols]

    logger.info("Patient-level RNA shape: %s", rna_t.shape)
    return rna_t


def load_and_prepare_clinical(clin_path: Path) -> pd.DataFrame:
    logger.info("Loading clinical data: %s", clin_path)
    clin = pd.read_csv(clin_path, sep="\t")

    if "attrib_name" in clin.columns:
        clin = clin.rename(columns={"attrib_name": "feature"})
    else:
        clin = clin.rename(columns={clin.columns[0]: "feature"})

    clin_t = clin.set_index("feature").T.reset_index()
    clin_t = clin_t.rename(columns={"index": "sample_id"})
    clin_t["patient_id"] = clin_t["sample_id"].apply(to_patient_id)

    required_cols = [
        "patient_id",
        "overall_survival",
        "status",
        "years_to_birth",
        "Tumor_purity",
        "pathologic_stage",
        "pathology_T_stage",
        "pathology_N_stage",
    ]

    missing = [c for c in required_cols if c not in clin_t.columns]
    if missing:
        raise ValueError(f"Missing expected clinical columns: {missing}")

    clin_v = clin_t[required_cols].copy()

    # Clean numeric fields
    clin_v["years_to_birth"] = pd.to_numeric(clin_v["years_to_birth"], errors="coerce")
    clin_v["Tumor_purity"] = pd.to_numeric(clin_v["Tumor_purity"], errors="coerce")

    clin_v["overall_survival"] = (
        clin_v["overall_survival"]
        .astype(str)
        .str.replace(",", ".", regex=False)
    )
    clin_v["overall_survival"] = pd.to_numeric(clin_v["overall_survival"], errors="coerce")
    clin_v["status"] = pd.to_numeric(clin_v["status"], errors="coerce")

    clin_v["age"] = -clin_v["years_to_birth"]

    # Simple transparent cleaning for non-outcome covariates
    clin_v["age"] = clin_v["age"].fillna(clin_v["age"].median())
    clin_v["Tumor_purity"] = clin_v["Tumor_purity"].fillna(clin_v["Tumor_purity"].median())

    for col in ["pathologic_stage", "pathology_T_stage", "pathology_N_stage"]:
        clin_v[col] = clin_v[col].fillna("Unknown")

    # Do not impute survival endpoint fields
    clin_v = clin_v.dropna(subset=["overall_survival", "status"]).copy()
    clin_v["status"] = clin_v["status"].astype(int)

    # Remove source variable after deriving age
    clin_v = clin_v.drop(columns=["years_to_birth"])

    logger.info("Prepared clinical shape: %s", clin_v.shape)
    return clin_v


def merge_rna_clinical(rna_t: pd.DataFrame, clin_v: pd.DataFrame) -> pd.DataFrame:
    logger.info("Merging patient-level RNA with clinical data")

    df = pd.merge(
        clin_v,
        rna_t,
        on="patient_id",
        how="inner"
    )

    logger.info("Merged matrix shape: %s", df.shape)

    # Optional safeguard: remove duplicated patient_id if any
    if df["patient_id"].duplicated().any():
        n_dup = int(df["patient_id"].duplicated().sum())
        logger.warning("Found %s duplicated patient_id rows; keeping first occurrence", n_dup)
        df = df.drop_duplicates(subset="patient_id", keep="first").copy()

    logger.info("Final merged matrix shape: %s", df.shape)
    return df


def save_outputs(df: pd.DataFrame) -> None:
    out_base = PROCESSED_DIR / "luad_rna_patient_matrix"

    logger.info("Saving patient-level RNA matrix")
    df.to_csv(f"{out_base}.csv", index=False)
    df.to_parquet(f"{out_base}.parquet", index=False)
    df.to_pickle(f"{out_base}.pkl")

    logger.info("Saved files:")
    logger.info(" - %s.csv", out_base)
    logger.info(" - %s.parquet", out_base)
    logger.info(" - %s.pkl", out_base)


def main() -> None:
    ensure_dirs()

    rna = load_rna_matrix(RNA_PATH)
    rna = clean_rna_matrix(rna)
    rna_t = transpose_rna_to_patient_level(rna)

    del rna
    gc.collect()

    clin_v = load_and_prepare_clinical(CLIN_PATH)

    df = merge_rna_clinical(rna_t, clin_v)

    del rna_t, clin_v
    gc.collect()

    save_outputs(df)

    logger.info("Multi-omics RNA patient matrix pipeline completed successfully")


if __name__ == "__main__":
    main()