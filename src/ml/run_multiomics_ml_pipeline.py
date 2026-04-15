from __future__ import annotations

from pathlib import Path
import logging
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import roc_auc_score, accuracy_score, roc_curve
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RNA_PATH = PROJECT_ROOT / "data" / "processed" / "luad_proliferation_score_dataset.parquet"
MULTIOMICS_SCORE_PATH = PROJECT_ROOT / "outputs" / "tables" / "proliferation_expr_meth_scores.csv"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
TABLE_DIR = OUTPUT_DIR / "tables"
FIG_DIR = OUTPUT_DIR / "figures"


def ensure_dirs() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)


def normalize_patient_id(series: pd.Series) -> pd.Series:
    return series.astype(str).str.replace(".", "-", regex=False)


def load_data() -> pd.DataFrame:
    logger.info("Loading RNA proliferation dataset")
    rna = pd.read_parquet(RNA_PATH)

    logger.info("Loading multi-omics scores")
    scores = pd.read_csv(MULTIOMICS_SCORE_PATH)

    rna["patient_id"] = normalize_patient_id(rna["patient_id"])
    scores["patient_id"] = normalize_patient_id(scores["patient_id"])

    df = pd.merge(rna, scores, on="patient_id", how="inner")
    logger.info("Merged shape: %s", df.shape)
    return df


def build_ml_target(df: pd.DataFrame, horizon_days: int = 730) -> pd.DataFrame:
    out = df.copy()

    # Positive class: survives beyond horizon
    # Negative class: event before or at horizon
    # Exclude censored before horizon
    keep_mask = (
        ((out["status"] == 1) & (out["overall_survival"] <= horizon_days)) |
        (out["overall_survival"] > horizon_days)
    )

    out = out.loc[keep_mask].copy()

    out["survival_2y"] = (out["overall_survival"] > horizon_days).astype(int)

    logger.info("ML cohort shape after horizon filtering: %s", out.shape)
    logger.info("Target balance:\n%s", out["survival_2y"].value_counts(dropna=False))

    return out


def get_feature_sets() -> dict[str, list[str]]:
    return {
        "rna_only": [
            "proliferation_score",
        ],
        "rna_methylation": [
            "proliferation_score",
            "proliferation_meth_score",
        ],
        "full_multiomics": [
            "proliferation_score",
            "proliferation_meth_score",
            "CD274",
            "Tumor_purity",
            "age",
            "pathologic_stage",
        ],
    }


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipe, numeric_cols),
        ("cat", categorical_pipe, categorical_cols),
    ])

    return preprocessor


def get_models() -> dict[str, object]:
    return {
        "logistic_regression": LogisticRegression(max_iter=2000, random_state=42),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=3,
            random_state=42,
        ),
        "gradient_boosting": GradientBoostingClassifier(random_state=42),
    }


def evaluate_model(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    model_name: str,
    feature_set_name: str,
    estimator: object,
) -> tuple[dict, np.ndarray]:
    preprocessor = build_preprocessor(X_train)

    clf = Pipeline([
        ("preprocessor", preprocessor),
        ("model", estimator),
    ])

    clf.fit(X_train, y_train)

    y_proba = clf.predict_proba(X_test)[:, 1]
    y_pred = clf.predict(X_test)

    auc = roc_auc_score(y_test, y_proba)
    acc = accuracy_score(y_test, y_pred)

    result = {
        "feature_set": feature_set_name,
        "model": model_name,
        "auc": auc,
        "accuracy": acc,
        "n_train": len(X_train),
        "n_test": len(X_test),
    }

    return result, y_proba, clf


def extract_feature_importance(clf: Pipeline, X_train: pd.DataFrame) -> pd.DataFrame:
    pre = clf.named_steps["preprocessor"]
    model = clf.named_steps["model"]

    feature_names = pre.get_feature_names_out()

    if hasattr(model, "coef_"):
        importance = np.abs(model.coef_[0])
    elif hasattr(model, "feature_importances_"):
        importance = model.feature_importances_
    else:
        return pd.DataFrame(columns=["feature", "importance"])

    out = pd.DataFrame({
        "feature": feature_names,
        "importance": importance,
    }).sort_values("importance", ascending=False)

    return out


def plot_roc_curves(curves: list[dict]) -> None:
    plt.figure(figsize=(8, 6))

    for item in curves:
        fpr, tpr, _ = roc_curve(item["y_true"], item["y_proba"])
        label = f'{item["feature_set"]} | {item["model"]} (AUC={item["auc"]:.3f})'
        plt.plot(fpr, tpr, label=label)

    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("ROC curves for multi-omics survival-at-2y models")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "multiomics_ml_roc_curves.png", dpi=300)
    plt.close()


def main() -> None:
    ensure_dirs()

    df = load_data()
    df = build_ml_target(df, horizon_days=730)

    feature_sets = get_feature_sets()
    models = get_models()

    all_results = []
    roc_items = []

    for feature_set_name, feature_cols in feature_sets.items():
        logger.info("Running feature set: %s", feature_set_name)

        tmp = df[feature_cols + ["survival_2y"]].dropna().copy()
        X = tmp[feature_cols]
        y = tmp["survival_2y"]

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.25,
            random_state=42,
            stratify=y,
        )

        best_auc = -np.inf
        best_clf = None
        best_model_name = None

        for model_name, estimator in models.items():
            result, y_proba, clf = evaluate_model(
                X_train, X_test, y_train, y_test,
                model_name=model_name,
                feature_set_name=feature_set_name,
                estimator=estimator,
            )
            all_results.append(result)

            roc_items.append({
                "feature_set": feature_set_name,
                "model": model_name,
                "auc": result["auc"],
                "y_true": y_test,
                "y_proba": y_proba,
            })

            logger.info(
                "%s | %s -> AUC=%.3f, ACC=%.3f",
                feature_set_name, model_name, result["auc"], result["accuracy"]
            )

            if result["auc"] > best_auc:
                best_auc = result["auc"]
                best_clf = clf
                best_model_name = model_name

        if best_clf is not None:
            fi = extract_feature_importance(best_clf, X_train)
            fi.to_csv(
                TABLE_DIR / f"feature_importance_{feature_set_name}_{best_model_name}.csv",
                index=False,
            )

    results_df = pd.DataFrame(all_results).sort_values(
        ["auc", "accuracy"], ascending=False
    )
    results_df.to_csv(TABLE_DIR / "multiomics_ml_model_comparison.csv", index=False)

    plot_roc_curves(roc_items)

    logger.info("Top ML results:\n%s", results_df.to_string(index=False))
    logger.info("Multi-omics ML pipeline completed successfully")


if __name__ == "__main__":
    main()