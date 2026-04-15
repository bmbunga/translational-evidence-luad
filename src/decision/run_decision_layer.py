from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "outputs"
TABLE_DIR = OUTPUT_DIR / "tables"
REPORT_DIR = OUTPUT_DIR / "reports"

TABLE_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def build_decision_scores():
    scores = {
        "biological_plausibility": 25,
        "clinical_signal": 8,
        "robustness": 6,
        "actionability": 7,
    }

    df = pd.DataFrame(
        [{"domain": k, "score": v} for k, v in scores.items()]
    )
    df["max_score"] = [30, 30, 20, 20]
    df["normalized"] = df["score"] / df["max_score"]

    total_score = df["score"].sum()

    if total_score >= 70:
        decision = "Go"
    elif total_score >= 45:
        decision = "Conditional Go"
    else:
        decision = "No-Go"

    return df, total_score, decision


def write_decision_memo(total_score, decision):
    memo = f"""# Decision Memo — CD274 in TCGA LUAD

## Objective
Assess whether CD274 can be advanced as a decision-relevant biomarker in early LUAD development.

## Summary
Total score: {total_score}/100  
Decision: **{decision}**

## Interpretation
CD274 shows biologically meaningful association with tumor microenvironment, particularly tumor purity, supporting its translational relevance.

However, its association with overall survival was not robust across multiple survival modeling strategies, including binary, continuous, time-dependent, and interaction-based Cox models.

A spline-based model suggested possible non-linearity, but the signal was modest and not consistently replicated across alternative specifications.

## Recommendation
CD274 should **not** be advanced as a standalone prognostic biomarker.

It may still be considered as an **exploratory translational biomarker** for:
- biological stratification
- hypothesis generation
- future enrichment strategies combined with other markers

## Decision
**{decision}**
"""

    with open(REPORT_DIR / "decision_memo_cd274.md", "w") as f:
        f.write(memo)


def main():
    df, total_score, decision = build_decision_scores()
    df.to_csv(TABLE_DIR / "decision_score_cd274.csv", index=False)
    write_decision_memo(total_score, decision)
    print(df)
    print(f"Total score: {total_score}/100")
    print(f"Decision: {decision}")


if __name__ == "__main__":
    main()