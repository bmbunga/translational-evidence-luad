import pandas as pd
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)

RAW_PATH = Path("data/raw/methylation")
OUTPUT_PATH = Path("data/processed/luad_methylation_patient_matrix.parquet")


def load_methylation():
    files = list(RAW_PATH.glob("*.cct"))
    if not files:
        raise FileNotFoundError("No methylation file found")

    path = files[0]
    logging.info(f"Loading methylation file: {path}")

    df = pd.read_csv(path, sep="\t")

    return df


def transform(df):
    # rename first column → gene
    df = df.rename(columns={df.columns[0]: "gene"})

    # transpose → patient x gene
    df_t = df.set_index("gene").T

    # reset index → patient_id
    df_t.index.name = "patient_id"
    df_t = df_t.reset_index()

    logging.info(f"Transformed shape: {df_t.shape}")

    return df_t


def save(df):
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUTPUT_PATH, index=False)
    logging.info(f"Saved to {OUTPUT_PATH}")


def main():
    df = load_methylation()
    df_t = transform(df)
    save(df_t)


if __name__ == "__main__":
    main()