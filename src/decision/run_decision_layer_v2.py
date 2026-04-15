from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "outputs"
TABLE_DIR = OUTPUT_DIR / "tables"
REPORT_DIR = OUTPUT_DIR / "reports"

TABLE_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def build_scores():
    scores = {
        "biological_plausibility": 28,
        "clinical_signal": 26,
        "robustness": 22,
        "actionability": 20,
    }

    max_scores = {
        "biological_plausibility": 30,
        "clinical_signal": 30,
        "robustness": 25,
        "actionability": 25,
    }

    rows = []
    for k, v in scores.items():
        rows.append({
            "domain": k,
            "score": v,
            "max_score": max_scores[k],
            "normalized": v / max_scores[k],
        })

    df = pd.DataFrame(rows)
    total_score = int(df["score"].sum())
    total_max = int(df["max_score"].sum())

    if total_score >= 75:
        decision = "Go"
    elif total_score >= 50:
        decision = "Conditional Go"
    else:
        decision = "No-Go"

    return df, total_score, total_max, decision


def write_memo(total_score, total_max, decision):
    memo = f"""# Decision Memo — Proliferation Program in LUAD

## Objective
Assess whether a proliferation-based transcriptomic signal should be advanced as a decision-relevant prognostic biomarker in LUAD.

## Summary
Total score: {total_score}/{total_max}  
Decision: **{decision}**

## Key findings
A proliferation-based transcriptomic score derived from survival-associated genes demonstrated strong prognostic value in LUAD.

The score showed:
- strong association with overall survival
- a large hazard ratio
- strong statistical significance
- better prognostic utility than CD274 alone

By contrast, CD274 did not show robust or consistent prognostic value across binary, continuous, spline, time-dependent, and interaction-based survival models.

## Interpretation
The dominant survival signal in this cohort appears to be driven by tumor proliferation programs, including mitotic and cell-cycle processes, rather than isolated immune checkpoint expression.

## Recommendation
- **Go** for proliferation-based prognostic modeling
- **No-Go** for CD274 as a standalone prognostic biomarker
- **Conditional Go** for extending the model using multi-omics integration (methylation, CNV, immune context)

## Decision
**{decision}**
"""
    with open(REPORT_DIR / "decision_memo_proliferation_v2.md", "w") as f:
        f.write(memo)


def main():
    df, total_score, total_max, decision = build_scores()
    df.to_csv(TABLE_DIR / "decision_score_proliferation_v2.csv", index=False)
    write_memo(total_score, total_max, decision)

    print(df)
    print(f"Total score: {total_score}/{total_max}")
    print(f"Decision: {decision}")


if __name__ == "__main__":
    main()