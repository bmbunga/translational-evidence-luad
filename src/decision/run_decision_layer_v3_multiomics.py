from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "outputs"
TABLE_DIR = OUTPUT_DIR / "tables"
REPORT_DIR = OUTPUT_DIR / "reports"

TABLE_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def build_scores():
    rows = [
        {
            "domain": "rna_prognostic_signal",
            "score": 29,
            "max_score": 30,
            "comment": "Strong and highly significant prognostic signal from proliferation_score."
        },
        {
            "domain": "methylation_mechanistic_support",
            "score": 18,
            "max_score": 25,
            "comment": "Methylation is strongly linked to expression and supports upstream biological regulation."
        },
        {
            "domain": "multiomics_incremental_value",
            "score": 14,
            "max_score": 20,
            "comment": "RNA+methylation slightly improves model fit versus RNA alone."
        },
        {
            "domain": "cd274_independent_value",
            "score": 3,
            "max_score": 15,
            "comment": "CD274 adds little independent prognostic value once proliferation is modeled."
        },
        {
            "domain": "actionability",
            "score": 19,
            "max_score": 20,
            "comment": "The proliferation program is actionable as a prognostic and translational stratification framework."
        },
    ]

    df = pd.DataFrame(rows)
    df["normalized"] = df["score"] / df["max_score"]

    total_score = int(df["score"].sum())
    total_max = int(df["max_score"].sum())

    if total_score >= 80:
        decision = "Go"
    elif total_score >= 55:
        decision = "Conditional Go"
    else:
        decision = "No-Go"

    return df, total_score, total_max, decision


def write_memo(df: pd.DataFrame, total_score: int, total_max: int, decision: str) -> None:
    memo = f"""# Decision Memo — Multi-omics LUAD Biomarker Strategy

## Objective
Assess whether a multi-omics framework integrating transcriptomic proliferation and DNA methylation should be advanced as a decision-relevant prognostic and translational model in LUAD.

## Summary
Total score: {total_score}/{total_max}  
Decision: **{decision}**

## Key findings
A proliferation-based RNA score demonstrated strong prognostic value and outperformed CD274 as a standalone biomarker.

DNA methylation showed strong inverse association with expression for several proliferation-associated genes and CD274, supporting an upstream regulatory role.

In combined Cox modeling, methylation added limited incremental prognostic value beyond RNA, while CD274 remained non-significant.

## Interpretation
The dominant prognostic signal in this LUAD cohort is carried by a proliferative transcriptomic program.
DNA methylation contributes mechanistic context and helps explain upstream regulation, but RNA expression remains the most proximal and prognostically informative layer.
CD274 is biologically relevant but not decision-sufficient as a standalone prognostic marker.

## Recommendation
- **Go** for a proliferation-centered prognostic framework
- **Conditional Go** for methylation as a mechanistic support layer
- **No-Go** for CD274 as a standalone prognostic biomarker
- **Go** for multi-omics expansion if the objective is mechanistic refinement, translational stratification, or portfolio positioning

## Domain scores
{df.to_string(index=False)}

## Final decision
**{decision}**
"""
    with open(REPORT_DIR / "decision_memo_multiomics_v3.md", "w") as f:
        f.write(memo)


def main():
    df, total_score, total_max, decision = build_scores()
    df.to_csv(TABLE_DIR / "decision_score_multiomics_v3.csv", index=False)
    write_memo(df, total_score, total_max, decision)

    print(df)
    print(f"Total score: {total_score}/{total_max}")
    print(f"Decision: {decision}")


if __name__ == "__main__":
    main()