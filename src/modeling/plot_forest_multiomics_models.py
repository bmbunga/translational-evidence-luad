from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"

FIG_DIR.mkdir(parents=True, exist_ok=True)

FILES = {
    "RNA only": TABLE_DIR / "cox_rna_proliferation_summary.csv",
    "Methylation only": TABLE_DIR / "cox_methylation_proliferation_summary.csv",
    "RNA + Methylation": TABLE_DIR / "cox_rna_plus_methylation_summary.csv",
    "RNA + Methylation + CD274": TABLE_DIR / "cox_rna_plus_methylation_plus_cd274_summary.csv",
}

TERMS_OF_INTEREST = {
    "proliferation_score": "RNA proliferation score",
    "proliferation_meth_score": "Methylation proliferation score",
    "CD274": "CD274",
}


def load_and_filter() -> pd.DataFrame:
    rows = []

    for model_name, path in FILES.items():
        df = pd.read_csv(path)

        for _, row in df.iterrows():
            term = row["term"]
            if term in TERMS_OF_INTEREST:
                rows.append({
                    "model": model_name,
                    "term": term,
                    "label": TERMS_OF_INTEREST[term],
                    "hr": row["exp(coef)"],
                    "low": row["exp(coef) lower 95%"],
                    "high": row["exp(coef) upper 95%"],
                    "p": row["p"],
                })

    out = pd.DataFrame(rows)
    return out


def make_plot(df: pd.DataFrame) -> None:
    if df.empty:
        raise RuntimeError("No matching terms found for forest plot.")

    df = df.copy()
    df["display"] = df["model"] + " | " + df["label"]

    # Plot order
    df = df.iloc[::-1].reset_index(drop=True)

    y = range(len(df))

    plt.figure(figsize=(10, 6))
    plt.errorbar(
        x=df["hr"],
        y=y,
        xerr=[df["hr"] - df["low"], df["high"] - df["hr"]],
        fmt="o",
        capsize=4,
    )

    plt.axvline(1.0, linestyle="--")
    plt.yticks(y, df["display"])
    plt.xlabel("Hazard ratio (95% CI)")
    plt.title("Forest plot of key effects across multi-omics Cox models")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "forest_plot_multiomics_models.png", dpi=300)
    plt.close()


def save_table(df: pd.DataFrame) -> None:
    df.to_csv(TABLE_DIR / "forest_plot_multiomics_models_table.csv", index=False)


def main():
    df = load_and_filter()
    save_table(df)
    make_plot(df)
    print(df)


if __name__ == "__main__":
    main()