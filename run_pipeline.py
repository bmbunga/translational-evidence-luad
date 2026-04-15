from __future__ import annotations

import argparse
import logging
import subprocess
import sys
import time
from pathlib import Path


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent
PYTHON_EXEC = sys.executable  # utilise le python du venv actif


PIPELINE_STEPS = {
    # Core data
    "build_luad_dataset": "src/data/build_luad_dataset.py",
    "build_rna_matrix": "src/multiomics/build_rna_patient_matrix.py",
    "build_methylation_matrix": "src/multiomics/build_methylation_patient_matrix.py",

    # Biomarker / survival
    "biomarker": "src/biomarker/run_cd274_analysis.py",
    "survival_binary": "src/modeling/run_survival.py",
    "survival_continuous": "src/modeling/run_survival_continuous.py",
    "survival_splines": "src/modeling/run_survival_splines.py",
    "survival_time_dependent": "src/modeling/run_survival_time_dependent.py",
    "interaction_biology": "src/modeling/run_interaction_biology.py",
    "compare_survival_models": "src/modeling/compare_survival_models.py",
    "plot_spline_effect": "src/modeling/plot_spline_effect.py",

    # Multi-omics
    "gene_survival_screen": "src/multiomics/run_gene_survival_screen.py",
    "go_enrichment": "src/multiomics/run_go_enrichment.py",
    "build_proliferation_score": "src/multiomics/build_proliferation_score.py",
    "proliferation_survival": "src/multiomics/run_proliferation_survival.py",
    "plot_km_proliferation": "src/multiomics/plot_km_proliferation_publication.py",
    "methylation_expression_link": "src/multiomics/run_methylation_expression_link.py",
    "multiomics_cox": "src/multiomics/run_multiomics_cox.py",

    # ML
    "multiomics_ml": "src/ml/run_multiomics_ml_pipeline.py",

    # Decision
    "decision_v1": "src/decision/run_decision_layer.py",
    "decision_v2": "src/decision/run_decision_layer_v2.py",
    "decision_v3": "src/decision/run_decision_layer_v3_multiomics.py",

    # Plotting / reporting
    "forest_plot_multiomics": "src/modeling/plot_forest_multiomics_models.py",
}


PRESET_PIPELINES = {
    "minimal": [
        "build_luad_dataset",
        "biomarker",
        "survival_binary",
        "decision_v1",
    ],
    "survival_suite": [
        "survival_binary",
        "survival_continuous",
        "survival_splines",
        "survival_time_dependent",
        "interaction_biology",
        "compare_survival_models",
        "plot_spline_effect",
    ],
    "multiomics_core": [
        "build_rna_matrix",
        "gene_survival_screen",
        "go_enrichment",
        "build_proliferation_score",
        "proliferation_survival",
        "plot_km_proliferation",
    ],
    "multiomics_extended": [
        "build_methylation_matrix",
        "methylation_expression_link",
        "multiomics_cox",
        "forest_plot_multiomics",
        "decision_v3",
    ],
    "ml_only": [
        "multiomics_ml",
    ],
    "full": [
        "build_luad_dataset",
        "biomarker",
        "survival_binary",
        "survival_continuous",
        "survival_splines",
        "survival_time_dependent",
        "interaction_biology",
        "compare_survival_models",
        "plot_spline_effect",
        "build_rna_matrix",
        "gene_survival_screen",
        "go_enrichment",
        "build_proliferation_score",
        "proliferation_survival",
        "plot_km_proliferation",
        "build_methylation_matrix",
        "methylation_expression_link",
        "multiomics_cox",
        "forest_plot_multiomics",
        "multiomics_ml",
        "decision_v3",
    ],
}


def run_script(script_path: str, dry_run: bool = False) -> None:
    full_path = PROJECT_ROOT / script_path

    if not full_path.exists():
        raise FileNotFoundError(f"Script not found: {full_path}")

    cmd = [PYTHON_EXEC, str(full_path)]

    if dry_run:
        logger.info("[DRY RUN] %s", " ".join(cmd))
        return

    logger.info("Running: %s", script_path)
    start = time.time()

    result = subprocess.run(
        cmd,
        cwd=PROJECT_ROOT,
        check=False,
    )

    elapsed = time.time() - start

    if result.returncode != 0:
        raise RuntimeError(
            f"Step failed: {script_path} (exit code {result.returncode})"
        )

    logger.info("Completed: %s in %.1fs", script_path, elapsed)


def resolve_steps(args: argparse.Namespace) -> list[str]:
    selected_steps: list[str] = []

    if args.pipeline:
        if args.pipeline not in PRESET_PIPELINES:
            raise ValueError(
                f"Unknown pipeline preset '{args.pipeline}'. "
                f"Available: {', '.join(PRESET_PIPELINES)}"
            )
        selected_steps.extend(PRESET_PIPELINES[args.pipeline])

    if args.step:
        for step in args.step:
            if step not in PIPELINE_STEPS:
                raise ValueError(
                    f"Unknown step '{step}'. Available: {', '.join(PIPELINE_STEPS)}"
                )
            selected_steps.append(step)

    if not selected_steps:
        raise ValueError(
            "No steps selected. Use --pipeline or --step. "
            "Example: python run_pipeline.py --pipeline full"
        )

    # déduplication en gardant l'ordre
    deduped = []
    seen = set()
    for s in selected_steps:
        if s not in seen:
            deduped.append(s)
            seen.add(s)

    return deduped


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the translational-evidence pipeline."
    )

    parser.add_argument(
        "--pipeline",
        type=str,
        choices=sorted(PRESET_PIPELINES.keys()),
        help="Run a named preset pipeline.",
    )

    parser.add_argument(
        "--step",
        action="append",
        help=(
            "Run one or more individual steps. "
            "Can be repeated, e.g. --step build_rna_matrix --step gene_survival_screen"
        ),
    )

    parser.add_argument(
        "--list",
        action="store_true",
        help="List available steps and pipeline presets.",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without executing them.",
    )

    return parser


def print_available() -> None:
    print("\nAvailable steps:")
    for name, path in PIPELINE_STEPS.items():
        print(f"  - {name:28s} -> {path}")

    print("\nAvailable pipeline presets:")
    for name, steps in PRESET_PIPELINES.items():
        print(f"  - {name}:")
        for s in steps:
            print(f"      * {s}")
    print()


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.list:
        print_available()
        return

    steps = resolve_steps(args)

    logger.info("Selected steps: %s", ", ".join(steps))

    for step in steps:
        script_path = PIPELINE_STEPS[step]
        run_script(script_path, dry_run=args.dry_run)

    logger.info("Pipeline finished successfully.")


if __name__ == "__main__":
    main()