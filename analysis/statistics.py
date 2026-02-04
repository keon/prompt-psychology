"""
Statistical analysis for the psychology-framed feedback experiment.

Implements:
- Paired sign tests for pairwise comparisons
- Mixed-effects models for accounting for task and rater variability
- Effect size calculations
- Subgroup analysis by task category
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import stats
try:
    import statsmodels.formula.api as smf
    from statsmodels.stats.contingency_tables import mcnemar
    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False

try:
    import pingouin as pg
    HAS_PINGOUIN = True
except ImportError:
    HAS_PINGOUIN = False

from config import CONFIG, DECISION_CRITERIA


@dataclass
class PairwiseTestResult:
    """Result of a pairwise comparison test."""
    condition_a: str
    condition_b: str
    n_comparisons: int
    wins_a: int
    wins_b: int
    ties: int
    win_rate_a: float
    win_rate_b: float
    p_value: float
    test_type: str
    significant: bool
    effect_size: float  # Win rate difference
    confidence_interval: tuple[float, float]


@dataclass
class CategoryAnalysis:
    """Analysis results for a single task category."""
    category: str
    n_tasks: int
    results: dict[str, PairwiseTestResult]  # comparison -> result
    effect_significant: bool


def run_paired_sign_test(
    wins_a: int,
    wins_b: int,
    ties: int = 0,
    alternative: Literal["two-sided", "greater", "less"] = "two-sided"
) -> tuple[float, str]:
    """
    Run a paired sign test for pairwise comparison results.
    
    Args:
        wins_a: Number of times A won
        wins_b: Number of times B won
        ties: Number of ties (excluded from test)
        alternative: Alternative hypothesis
    
    Returns:
        (p_value, test_description)
    """
    # Sign test: binomial test on wins
    n = wins_a + wins_b  # Ties excluded
    
    if n == 0:
        return 1.0, "No non-tied comparisons"
    
    # Under null hypothesis, P(A wins) = 0.5
    if alternative == "two-sided":
        p_value = stats.binom_test(wins_a, n, 0.5, alternative="two-sided")
    elif alternative == "greater":
        # Test if A wins more than expected
        p_value = stats.binom_test(wins_a, n, 0.5, alternative="greater")
    else:
        p_value = stats.binom_test(wins_a, n, 0.5, alternative="less")
    
    return p_value, f"Sign test (n={n})"


def calculate_wilson_ci(
    successes: int,
    trials: int,
    confidence: float = 0.95
) -> tuple[float, float]:
    """
    Calculate Wilson score confidence interval for a proportion.
    
    More accurate than normal approximation, especially for small samples.
    """
    if trials == 0:
        return (0.0, 1.0)
    
    z = stats.norm.ppf(1 - (1 - confidence) / 2)
    p_hat = successes / trials
    
    denominator = 1 + z**2 / trials
    center = (p_hat + z**2 / (2 * trials)) / denominator
    margin = z * np.sqrt((p_hat * (1 - p_hat) + z**2 / (4 * trials)) / trials) / denominator
    
    return (max(0, center - margin), min(1, center + margin))


def run_mixed_effects_model(
    df: pd.DataFrame,
    outcome: str = "win",
    condition_col: str = "condition",
    task_col: str = "task_id",
    rater_col: str = "rater_id",
) -> dict[str, Any]:
    """
    Run mixed-effects logistic regression for pairwise wins.
    
    Model: win ~ condition + (1|task) + (1|rater)
    
    Args:
        df: DataFrame with columns for outcome, condition, task, rater
        outcome: Name of binary outcome column (1=win, 0=loss)
        condition_col: Name of condition column
        task_col: Name of task random effect column
        rater_col: Name of rater random effect column
    
    Returns:
        Dictionary with model results
    """
    if not HAS_STATSMODELS:
        return {"error": "statsmodels not installed"}
    
    # Build formula
    formula = f"{outcome} ~ C({condition_col})"
    
    try:
        # Mixed-effects logistic regression
        model = smf.mixedlm(
            formula,
            df,
            groups=df[task_col],
            # Note: statsmodels mixedlm doesn't easily support crossed random effects
            # For full crossed design, use R's lme4 or pymer4
        )
        result = model.fit()
        
        return {
            "converged": True,
            "coefficients": result.params.to_dict(),
            "std_errors": result.bse.to_dict(),
            "p_values": result.pvalues.to_dict(),
            "aic": result.aic,
            "bic": result.bic,
            "summary": str(result.summary()),
        }
    
    except Exception as e:
        return {"error": str(e)}


def calculate_effect_sizes(
    wins_a: int,
    wins_b: int,
    ties: int = 0
) -> dict[str, float]:
    """
    Calculate effect sizes for pairwise comparisons.
    
    Returns multiple effect size measures.
    """
    total = wins_a + wins_b + ties
    non_tied = wins_a + wins_b
    
    if non_tied == 0:
        return {
            "win_rate_diff": 0.0,
            "odds_ratio": 1.0,
            "cohens_h": 0.0,
        }
    
    p_a = wins_a / non_tied
    p_b = wins_b / non_tied
    
    # Win rate difference (primary metric)
    win_rate_diff = p_a - p_b
    
    # Odds ratio
    if wins_b > 0:
        odds_ratio = wins_a / wins_b
    else:
        odds_ratio = float('inf') if wins_a > 0 else 1.0
    
    # Cohen's h (effect size for proportions)
    phi_a = 2 * np.arcsin(np.sqrt(p_a))
    phi_b = 2 * np.arcsin(np.sqrt(p_b))
    cohens_h = phi_a - phi_b
    
    return {
        "win_rate_diff": win_rate_diff,
        "odds_ratio": odds_ratio,
        "cohens_h": cohens_h,
        "win_rate_a": p_a,
        "win_rate_b": p_b,
    }


def analyze_pairwise_comparison(
    comparisons: list[dict],
    condition_a: str,
    condition_b: str,
    alpha: float = 0.05,
) -> PairwiseTestResult:
    """
    Analyze pairwise comparison results for two conditions.
    
    Args:
        comparisons: List of comparison results
        condition_a: First condition ID
        condition_b: Second condition ID
        alpha: Significance level
    
    Returns:
        PairwiseTestResult with statistical analysis
    """
    # Count wins
    wins_a = 0
    wins_b = 0
    ties = 0
    
    for comp in comparisons:
        conditions = comp.get("conditions_compared", [])
        if set(conditions) != {condition_a, condition_b}:
            continue
        
        # Get all ratings for this comparison
        for rating in comp.get("ratings", []):
            winner = rating.get("winner")
            display_order = comp.get("display_order", conditions)
            
            # Map back to conditions
            if winner == "response_1":
                actual_winner = display_order[0]
            elif winner == "response_2":
                actual_winner = display_order[1]
            else:
                ties += 1
                continue
            
            if actual_winner == condition_a:
                wins_a += 1
            elif actual_winner == condition_b:
                wins_b += 1
    
    # Run statistical test
    p_value, test_type = run_paired_sign_test(wins_a, wins_b, ties)
    
    # Calculate effect sizes
    effects = calculate_effect_sizes(wins_a, wins_b, ties)
    
    # Confidence interval on win rate
    n_non_tied = wins_a + wins_b
    ci = calculate_wilson_ci(wins_a, n_non_tied)
    
    return PairwiseTestResult(
        condition_a=condition_a,
        condition_b=condition_b,
        n_comparisons=len(comparisons),
        wins_a=wins_a,
        wins_b=wins_b,
        ties=ties,
        win_rate_a=effects["win_rate_a"],
        win_rate_b=effects["win_rate_b"],
        p_value=p_value,
        test_type=test_type,
        significant=p_value < alpha,
        effect_size=effects["win_rate_diff"],
        confidence_interval=ci,
    )


def analyze_by_category(
    comparisons: list[dict],
    comparison_pairs: list[tuple[str, str]],
    alpha: float = 0.05,
) -> dict[str, CategoryAnalysis]:
    """
    Run analysis separately for each task category.
    
    Args:
        comparisons: All comparison results
        comparison_pairs: List of condition pairs to analyze
        alpha: Significance level
    
    Returns:
        Dictionary of category -> CategoryAnalysis
    """
    # Group by category
    by_category: dict[str, list[dict]] = {}
    
    for comp in comparisons:
        category = comp.get("task_category", "unknown")
        if category not in by_category:
            by_category[category] = []
        by_category[category].append(comp)
    
    # Analyze each category
    results = {}
    
    for category, cat_comparisons in by_category.items():
        pair_results = {}
        any_significant = False
        
        for cond_a, cond_b in comparison_pairs:
            result = analyze_pairwise_comparison(
                cat_comparisons, cond_a, cond_b, alpha
            )
            pair_results[f"{cond_a}_vs_{cond_b}"] = result
            
            # Check if C > A (primary hypothesis)
            if cond_a == "A" and cond_b == "C" and result.significant:
                if result.effect_size > 0:  # C wins more
                    any_significant = True
        
        results[category] = CategoryAnalysis(
            category=category,
            n_tasks=len(set(c["task_id"] for c in cat_comparisons)),
            results=pair_results,
            effect_significant=any_significant,
        )
    
    return results


class ExperimentAnalyzer:
    """
    Main analysis class for the experiment.
    """
    
    def __init__(
        self,
        results_path: str | Path | None = None,
        human_eval_path: str | Path | None = None,
    ):
        self.results_path = Path(results_path) if results_path else None
        self.human_eval_path = Path(human_eval_path) if human_eval_path else None
        
        self.generation_results = None
        self.human_eval_results = None
    
    def load_data(self):
        """Load experiment data from files."""
        if self.results_path and self.results_path.exists():
            with open(self.results_path) as f:
                self.generation_results = json.load(f)
        
        if self.human_eval_path and self.human_eval_path.exists():
            with open(self.human_eval_path) as f:
                self.human_eval_results = json.load(f)
    
    def run_primary_analysis(self) -> dict[str, Any]:
        """
        Run the primary hypothesis test: C > A.
        
        Returns comprehensive analysis results.
        """
        if not self.human_eval_results:
            return {"error": "No human evaluation data loaded"}
        
        comparisons = self.human_eval_results.get("results", [])
        
        # Primary test: C vs A
        primary_result = analyze_pairwise_comparison(
            comparisons, "A", "C",
            alpha=CONFIG.significance_level
        )
        
        # Secondary tests
        secondary_results = {
            "A_vs_B": analyze_pairwise_comparison(comparisons, "A", "B"),
            "B_vs_C": analyze_pairwise_comparison(comparisons, "B", "C"),
        }
        
        # Category subgroup analysis
        category_analysis = analyze_by_category(
            comparisons,
            [("A", "C"), ("A", "B"), ("B", "C")],
        )
        
        # Check decision criteria
        decision = self._evaluate_decision_criteria(
            primary_result, category_analysis
        )
        
        return {
            "primary_hypothesis": {
                "description": "C (psychology-framed) > A (neutral)",
                "result": self._result_to_dict(primary_result),
                "conclusion": "supported" if decision["primary_met"] else "not supported",
            },
            "secondary_hypotheses": {
                name: self._result_to_dict(result)
                for name, result in secondary_results.items()
            },
            "category_analysis": {
                cat: {
                    "n_tasks": analysis.n_tasks,
                    "effect_significant": analysis.effect_significant,
                    "results": {
                        name: self._result_to_dict(r)
                        for name, r in analysis.results.items()
                    },
                }
                for cat, analysis in category_analysis.items()
            },
            "decision": decision,
        }
    
    def _result_to_dict(self, result: PairwiseTestResult) -> dict:
        """Convert PairwiseTestResult to dictionary."""
        return {
            "wins_a": result.wins_a,
            "wins_b": result.wins_b,
            "ties": result.ties,
            "win_rate_a": round(result.win_rate_a, 3),
            "win_rate_b": round(result.win_rate_b, 3),
            "effect_size": round(result.effect_size, 3),
            "p_value": round(result.p_value, 4),
            "significant": result.significant,
            "confidence_interval": [round(x, 3) for x in result.confidence_interval],
            "test_type": result.test_type,
        }
    
    def _evaluate_decision_criteria(
        self,
        primary_result: PairwiseTestResult,
        category_analysis: dict[str, CategoryAnalysis],
    ) -> dict[str, Any]:
        """
        Evaluate pre-registered decision criteria.
        """
        criteria = DECISION_CRITERIA
        
        # Criterion 1: C beats A by required margin
        primary_met = (
            primary_result.significant and
            primary_result.effect_size >= criteria.primary_win_margin
        )
        
        # Criterion 2: Generalizes across categories
        categories_with_effect = sum(
            1 for analysis in category_analysis.values()
            if analysis.effect_significant
        )
        generalization_met = categories_with_effect >= criteria.min_categories_with_effect
        
        return {
            "primary_met": primary_met,
            "primary_effect_size": primary_result.effect_size,
            "required_margin": criteria.primary_win_margin,
            "generalization_met": generalization_met,
            "categories_with_effect": categories_with_effect,
            "required_categories": criteria.min_categories_with_effect,
            "overall_conclusion": "ACCEPT" if (primary_met and generalization_met) else "REJECT",
            "note": "Replication required before final acceptance" if criteria.requires_replication else None,
        }
    
    def generate_report(self, output_path: str | Path | None = None) -> str:
        """
        Generate a human-readable analysis report.
        """
        analysis = self.run_primary_analysis()
        
        if "error" in analysis:
            return f"Error: {analysis['error']}"
        
        report_lines = [
            "=" * 70,
            "PSYCHOLOGY-FRAMED FEEDBACK EXPERIMENT - ANALYSIS REPORT",
            "=" * 70,
            "",
            "PRIMARY HYPOTHESIS",
            "-" * 40,
            f"H1: Psychology-framed feedback (C) produces better outputs than neutral (A)",
            "",
        ]
        
        primary = analysis["primary_hypothesis"]["result"]
        report_lines.extend([
            f"Results:",
            f"  - C wins: {primary['wins_b']} times",
            f"  - A wins: {primary['wins_a']} times",
            f"  - Ties: {primary['ties']}",
            f"  - C win rate: {primary['win_rate_b']:.1%}",
            f"  - Effect size (win rate diff): {primary['effect_size']:.1%}",
            f"  - 95% CI: [{primary['confidence_interval'][0]:.1%}, {primary['confidence_interval'][1]:.1%}]",
            f"  - p-value: {primary['p_value']:.4f}",
            f"  - Significant: {'Yes' if primary['significant'] else 'No'}",
            "",
            f"Conclusion: {analysis['primary_hypothesis']['conclusion'].upper()}",
            "",
        ])
        
        report_lines.extend([
            "SECONDARY HYPOTHESES",
            "-" * 40,
        ])
        
        for name, result in analysis["secondary_hypotheses"].items():
            report_lines.extend([
                f"\n{name}:",
                f"  Effect size: {result['effect_size']:.1%}, p={result['p_value']:.4f}",
            ])
        
        report_lines.extend([
            "",
            "CATEGORY ANALYSIS",
            "-" * 40,
        ])
        
        for cat, cat_data in analysis["category_analysis"].items():
            status = "✓" if cat_data["effect_significant"] else "✗"
            report_lines.append(f"  {cat}: {status} (n={cat_data['n_tasks']} tasks)")
        
        report_lines.extend([
            "",
            "DECISION",
            "-" * 40,
        ])
        
        decision = analysis["decision"]
        report_lines.extend([
            f"Primary criterion met: {'Yes' if decision['primary_met'] else 'No'}",
            f"  (Effect: {decision['primary_effect_size']:.1%}, Required: {decision['required_margin']:.1%})",
            f"Generalization criterion met: {'Yes' if decision['generalization_met'] else 'No'}",
            f"  ({decision['categories_with_effect']}/{decision['required_categories']} categories)",
            "",
            f"OVERALL: {decision['overall_conclusion']}",
        ])
        
        if decision.get("note"):
            report_lines.append(f"Note: {decision['note']}")
        
        report_lines.extend(["", "=" * 70])
        
        report = "\n".join(report_lines)
        
        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w") as f:
                f.write(report)
        
        return report
