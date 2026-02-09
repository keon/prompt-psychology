"""Statistical analysis for the experiment."""

from .statistics import (
    ExperimentAnalyzer,
    run_paired_sign_test,
    run_mixed_effects_model,
    calculate_effect_sizes,
    analyze_by_category,
    # Bradley-Terry model
    fit_bradley_terry,
    bradley_terry_significance_test,
    BradleyTerryResult,
)

__all__ = [
    "ExperimentAnalyzer",
    "run_paired_sign_test",
    "run_mixed_effects_model",
    "calculate_effect_sizes",
    "analyze_by_category",
    # Bradley-Terry model
    "fit_bradley_terry",
    "bradley_terry_significance_test",
    "BradleyTerryResult",
]
