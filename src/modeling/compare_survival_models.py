from pathlib import Path
import logging
import numpy as np
import pandas as pd

from lifelines import CoxPHFitter

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "luad_cd274_survival_v1_clean.parquet"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"


def load_data():
    return pd.read_parquet(DATA_PATH)


def prepare_base(df):
    df_model = df.copy()
    df_model["Tumor_purity_centered"] = (
        df_model["Tumor_purity"] - df_model["Tumor_purity"].mean()
    )
    df_model["age_centered"] = df_model["age"] - df_model["age"].mean()
    df_model["CD274_z"] = (
        df_model["CD274_expression"] - df_model["CD274_expression"].mean()
    ) / df_model["CD274_expression"].std()
    df_model["log_time"] = np.log(df_model["overall_survival"].clip(lower=1.0))
    df_model["CD274_log_time"] = df_model["CD274_z"] * df_model["log_time"]
    df_model["pathologic_stage"] = df_model["pathologic_stage"].astype("category")
    return df_model.dropna().copy()


def fit_model(df_model, formula, name):
    cph = CoxPHFitter()
    cph.fit(
        df_model,
        duration_col="overall_survival",
        event_col="status",
        formula=formula,
    )

    summary = cph.summary.copy()
    summary["term"] = summary.index

    return {
        "name": name,
        "model": cph,
        "summary": summary,
        "loglik": cph.log_likelihood_,
        "aic": cph.AIC_partial_,
        "concordance": cph.concordance_index_,
        "n_params": summary.shape[0],
    }


def extract_cd274_message(summary, terms_of_interest):
    rows = summary[summary["term"].isin(terms_of_interest)].copy()
    if rows.empty:
        return "not present"

    sig = rows[rows["p"] < 0.05]
    if sig.empty:
        return "no significant CD274 signal"

    return "significant CD274-related term(s)"


def main():
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()
    df_model = prepare_base(df)

    specs = [
        {
            "name": "binary",
            "formula": "PDL1_high + Tumor_purity_centered + age_centered + C(pathologic_stage)",
            "cd274_terms": ["PDL1_high"],
        },
        {
            "name": "continuous",
            "formula": "CD274_z + Tumor_purity_centered + age_centered + C(pathologic_stage)",
            "cd274_terms": ["CD274_z"],
        },
        {
            "name": "spline",
            "formula": "bs(CD274_expression, df=4) + Tumor_purity_centered + age_centered + C(pathologic_stage)",
            "cd274_terms": [f"bs(CD274_expression, df=4)[{i}]" for i in range(1, 5)],
        },
        {
            "name": "time_dependent",
            "formula": "CD274_z + CD274_log_time + Tumor_purity_centered + age_centered + C(pathologic_stage)",
            "cd274_terms": ["CD274_z", "CD274_log_time"],
        },
    ]

    rows = []
    for spec in specs:
        result = fit_model(df_model, spec["formula"], spec["name"])
        result["summary"].to_csv(TABLE_DIR / f"cox_{spec['name']}_summary.csv", index=False)

        rows.append({
            "model_name": spec["name"],
            "partial_log_likelihood": result["loglik"],
            "partial_AIC": result["aic"],
            "concordance": result["concordance"],
            "n_params": result["n_params"],
            "cd274_signal": extract_cd274_message(result["summary"], spec["cd274_terms"]),
        })

    comparison = pd.DataFrame(rows).sort_values("partial_AIC")
    comparison.to_csv(TABLE_DIR / "survival_model_comparison.csv", index=False)

    print(comparison)


if __name__ == "__main__":
    main()