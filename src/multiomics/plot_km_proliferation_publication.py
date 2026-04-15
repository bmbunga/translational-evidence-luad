from pathlib import Path
import logging
import pandas as pd
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "luad_proliferation_score_dataset.parquet"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"


def load_data():
    return pd.read_parquet(DATA_PATH)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()

    high = df[df["proliferation_high"] == 1]
    low = df[df["proliferation_high"] == 0]

    kmf_high = KaplanMeierFitter()
    kmf_low = KaplanMeierFitter()

    plt.figure(figsize=(8, 6))

    kmf_low.fit(
        durations=low["overall_survival"],
        event_observed=low["status"],
        label="Proliferation low"
    )
    ax = kmf_low.plot_survival_function(ci_show=True)

    kmf_high.fit(
        durations=high["overall_survival"],
        event_observed=high["status"],
        label="Proliferation high"
    )
    kmf_high.plot_survival_function(ci_show=True, ax=ax)

    result = logrank_test(
        high["overall_survival"],
        low["overall_survival"],
        event_observed_A=high["status"],
        event_observed_B=low["status"]
    )

    plt.title("Kaplan–Meier Survival by Proliferation Score")
    plt.xlabel("Time (days)")
    plt.ylabel("Survival probability")
    plt.text(
        0.60,
        0.10,
        f"log-rank p = {result.p_value:.2e}",
        transform=ax.transAxes
    )
    plt.tight_layout()
    plt.savefig(FIG_DIR / "km_proliferation_publication.png", dpi=300)
    plt.close()

    pd.DataFrame({
        "group": ["low", "high"],
        "n": [low.shape[0], high.shape[0]],
        "events": [low["status"].sum(), high["status"].sum()]
    }).to_csv(TABLE_DIR / "km_proliferation_group_counts.csv", index=False)

    logger.info("Publication-ready KM plot saved")


if __name__ == "__main__":
    main()