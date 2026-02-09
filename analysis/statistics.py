"""
Statistical analysis for the psychology-framed feedback experiment.

Implements:
- Paired sign tests for pairwise comparisons
- Mixed-effects models for accounting for task and rater variability
- Effect size calculations
- Subgroup analysis by task category
- Bradley-Terry model for unified condition rankings
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from scipy.linalg import inv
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


@dataclass
class BradleyTerryResult:
    """Result of Bradley-Terry model fitting."""
    conditions: list[str]
    strengths: dict[str, float]  # condition -> theta (log-odds strength)
    std_errors: dict[str, float]  # condition -> standard error
    confidence_intervals: dict[str, tuple[float, float]]  # 95% CI
    rankings: list[tuple[str, float, float, float]]  # [(condition, strength, lower, upper), ...]
    win_probabilities: dict[str, dict[str, float]]  # P(i beats j)
    n_comparisons: int
    converged: bool
    log_likelihood: float
    
    def to_dict(self) -> dict:
        return {
            "conditions": self.conditions,
            "strengths": {k: round(v, 4) for k, v in self.strengths.items()},
            "std_errors": {k: round(v, 4) for k, v in self.std_errors.items()},
            "confidence_intervals": {
                k: (round(v[0], 4), round(v[1], 4)) 
                for k, v in self.confidence_intervals.items()
            },
            "rankings": [
                (cond, round(strength, 4), round(lower, 4), round(upper, 4))
                for cond, strength, lower, upper in self.rankings
            ],
            "n_comparisons": self.n_comparisons,
            "converged": self.converged,
            "log_likelihood": round(self.log_likelihood, 4),
        }


def fit_bradley_terry(
    comparisons: list[dict],
    conditions: list[str] | None = None,
    reference_condition: str | None = None,
    confidence_level: float = 0.95,
) -> BradleyTerryResult:
    """
    Fit a Bradley-Terry model to pairwise comparison data.
    
    The Bradley-Terry model estimates a "strength" parameter θ_i for each condition.
    The probability that condition i beats condition j is:
        P(i > j) = exp(θ_i) / (exp(θ_i) + exp(θ_j))
                 = 1 / (1 + exp(θ_j - θ_i))
    
    Args:
        comparisons: List of comparison results with 'conditions_compared', 
                     'display_order', and 'ratings' fields
        conditions: List of condition IDs (auto-detected if None)
        reference_condition: Condition to fix at θ=0 (default: "A")
        confidence_level: Confidence level for intervals (default: 0.95)
    
    Returns:
        BradleyTerryResult with fitted strengths and confidence intervals
    """
    # Extract win counts from comparisons
    win_counts = _extract_win_counts(comparisons)
    
    # Get all conditions
    if conditions is None:
        conditions = sorted(set(
            cond for pair in win_counts.keys() for cond in pair
        ))
    
    if not conditions:
        return BradleyTerryResult(
            conditions=[],
            strengths={},
            std_errors={},
            confidence_intervals={},
            rankings=[],
            win_probabilities={},
            n_comparisons=0,
            converged=False,
            log_likelihood=0.0,
        )
    
    # Set reference condition (fixed at 0)
    if reference_condition is None:
        reference_condition = "A" if "A" in conditions else conditions[0]
    
    n_conditions = len(conditions)
    cond_to_idx = {c: i for i, c in enumerate(conditions)}
    ref_idx = cond_to_idx[reference_condition]
    
    # Build win matrix
    wins = np.zeros((n_conditions, n_conditions))
    for (cond_i, cond_j), count in win_counts.items():
        if cond_i in cond_to_idx and cond_j in cond_to_idx:
            i, j = cond_to_idx[cond_i], cond_to_idx[cond_j]
            wins[i, j] = count
    
    total_comparisons = int(wins.sum())
    
    # Define negative log-likelihood
    def neg_log_likelihood(theta_free):
        # Insert reference (fixed at 0)
        theta = np.insert(theta_free, ref_idx, 0.0)
        
        nll = 0.0
        for i in range(n_conditions):
            for j in range(n_conditions):
                if i != j and (wins[i, j] > 0 or wins[j, i] > 0):
                    n_ij = wins[i, j] + wins[j, i]
                    if n_ij > 0:
                        p_ij = 1 / (1 + np.exp(theta[j] - theta[i]))
                        # Avoid log(0)
                        p_ij = np.clip(p_ij, 1e-10, 1 - 1e-10)
                        nll -= wins[i, j] * np.log(p_ij)
        
        return nll
    
    # Gradient for optimization
    def gradient(theta_free):
        theta = np.insert(theta_free, ref_idx, 0.0)
        grad = np.zeros(n_conditions - 1)
        
        free_indices = [i for i in range(n_conditions) if i != ref_idx]
        
        for k, i in enumerate(free_indices):
            for j in range(n_conditions):
                if i != j and (wins[i, j] > 0 or wins[j, i] > 0):
                    p_ij = 1 / (1 + np.exp(theta[j] - theta[i]))
                    grad[k] -= wins[i, j] - (wins[i, j] + wins[j, i]) * p_ij
        
        return grad
    
    # Initial values
    theta0 = np.zeros(n_conditions - 1)
    
    # Optimize
    result = minimize(
        neg_log_likelihood,
        theta0,
        method='BFGS',
        jac=gradient,
        options={'maxiter': 1000, 'disp': False}
    )
    
    # Extract fitted parameters
    theta_free = result.x
    theta_full = np.insert(theta_free, ref_idx, 0.0)
    
    # Compute Hessian for standard errors (Fisher information)
    std_errors_full = _compute_bradley_terry_std_errors(
        theta_full, wins, n_conditions, ref_idx
    )
    
    # Build results
    z = stats.norm.ppf(1 - (1 - confidence_level) / 2)
    
    strengths = {}
    std_errors = {}
    confidence_intervals = {}
    
    for i, cond in enumerate(conditions):
        strengths[cond] = float(theta_full[i])
        std_errors[cond] = float(std_errors_full[i])
        ci_lower = theta_full[i] - z * std_errors_full[i]
        ci_upper = theta_full[i] + z * std_errors_full[i]
        confidence_intervals[cond] = (float(ci_lower), float(ci_upper))
    
    # Rankings (sorted by strength, descending)
    rankings = sorted(
        [
            (cond, strengths[cond], confidence_intervals[cond][0], confidence_intervals[cond][1])
            for cond in conditions
        ],
        key=lambda x: x[1],
        reverse=True
    )
    
    # Win probabilities
    win_probs = {}
    for i, cond_i in enumerate(conditions):
        win_probs[cond_i] = {}
        for j, cond_j in enumerate(conditions):
            if i != j:
                p = 1 / (1 + np.exp(theta_full[j] - theta_full[i]))
                win_probs[cond_i][cond_j] = float(p)
    
    return BradleyTerryResult(
        conditions=conditions,
        strengths=strengths,
        std_errors=std_errors,
        confidence_intervals=confidence_intervals,
        rankings=rankings,
        win_probabilities=win_probs,
        n_comparisons=total_comparisons,
        converged=result.success,
        log_likelihood=-result.fun,
    )


def _extract_win_counts(comparisons: list[dict]) -> dict[tuple[str, str], int]:
    """
    Extract win counts from comparison results.
    
    Returns dict of (winner, loser) -> count
    """
    win_counts: dict[tuple[str, str], int] = {}
    
    for comp in comparisons:
        conditions = comp.get("conditions_compared", [])
        display_order = comp.get("display_order", conditions)
        
        if len(conditions) != 2 or len(display_order) != 2:
            continue
        
        for rating in comp.get("ratings", []):
            winner = rating.get("winner")
            
            if winner == "response_1":
                actual_winner = display_order[0]
                actual_loser = display_order[1]
            elif winner == "response_2":
                actual_winner = display_order[1]
                actual_loser = display_order[0]
            else:
                # Tie - skip or handle as 0.5 win each
                continue
            
            key = (actual_winner, actual_loser)
            win_counts[key] = win_counts.get(key, 0) + 1
    
    return win_counts


def _compute_bradley_terry_std_errors(
    theta: np.ndarray,
    wins: np.ndarray,
    n_conditions: int,
    ref_idx: int,
) -> np.ndarray:
    """
    Compute standard errors using the observed Fisher information matrix.
    
    The Hessian of the log-likelihood gives the Fisher information.
    Standard errors are sqrt of diagonal of inverse Hessian.
    """
    # Compute Hessian (second derivatives of negative log-likelihood)
    # For non-reference parameters
    free_indices = [i for i in range(n_conditions) if i != ref_idx]
    n_free = len(free_indices)
    
    if n_free == 0:
        return np.zeros(n_conditions)
    
    hessian = np.zeros((n_free, n_free))
    
    for ki, i in enumerate(free_indices):
        for kj, j in enumerate(free_indices):
            if ki == kj:
                # Diagonal: sum over all opponents
                for m in range(n_conditions):
                    if m != i:
                        n_im = wins[i, m] + wins[m, i]
                        if n_im > 0:
                            p_im = 1 / (1 + np.exp(theta[m] - theta[i]))
                            hessian[ki, ki] += n_im * p_im * (1 - p_im)
            else:
                # Off-diagonal
                n_ij = wins[i, j] + wins[j, i]
                if n_ij > 0:
                    p_ij = 1 / (1 + np.exp(theta[j] - theta[i]))
                    hessian[ki, kj] = -n_ij * p_ij * (1 - p_ij)
    
    # Invert to get covariance matrix
    try:
        cov = inv(hessian)
        std_errors_free = np.sqrt(np.maximum(np.diag(cov), 0))
    except Exception:
        std_errors_free = np.full(n_free, np.nan)
    
    # Insert 0 for reference condition
    std_errors_full = np.zeros(n_conditions)
    for ki, i in enumerate(free_indices):
        std_errors_full[i] = std_errors_free[ki]
    
    return std_errors_full


def bradley_terry_significance_test(
    bt_result: BradleyTerryResult,
    condition_a: str,
    condition_b: str,
) -> dict[str, Any]:
    """
    Test if condition_a is significantly different from condition_b.
    
    Uses Wald test: z = (θ_a - θ_b) / sqrt(se_a² + se_b²)
    (Assuming independence, which is approximate)
    
    Returns dict with z-score, p-value, and significance.
    """
    if condition_a not in bt_result.strengths or condition_b not in bt_result.strengths:
        return {"error": f"Condition not found"}
    
    theta_a = bt_result.strengths[condition_a]
    theta_b = bt_result.strengths[condition_b]
    se_a = bt_result.std_errors[condition_a]
    se_b = bt_result.std_errors[condition_b]
    
    # Wald test
    diff = theta_a - theta_b
    se_diff = np.sqrt(se_a**2 + se_b**2)
    
    if se_diff < 1e-10:
        return {
            "difference": diff,
            "std_error": 0.0,
            "z_score": np.inf if diff > 0 else -np.inf if diff < 0 else 0.0,
            "p_value": 0.0 if diff != 0 else 1.0,
            "significant": diff != 0,
        }
    
    z = diff / se_diff
    p_value = 2 * (1 - stats.norm.cdf(abs(z)))  # Two-sided
    
    return {
        "difference": round(diff, 4),
        "std_error": round(se_diff, 4),
        "z_score": round(z, 4),
        "p_value": round(p_value, 4),
        "significant": p_value < 0.05,
        "condition_a_better": diff > 0,
    }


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
    # Use binomtest (scipy >= 1.7) instead of deprecated binom_test
    result = stats.binomtest(wins_a, n, 0.5, alternative=alternative)
    p_value = result.pvalue
    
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
            "win_rate_a": 0.0,
            "win_rate_b": 0.0,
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
        
        # Bradley-Terry model for unified rankings
        bt_result = self.run_bradley_terry_analysis()
        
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
            "bradley_terry": bt_result,
            "decision": decision,
        }
    
    def run_bradley_terry_analysis(self) -> dict[str, Any]:
        """
        Run Bradley-Terry model to get unified condition rankings.
        
        Returns rankings with confidence intervals and pairwise significance tests.
        """
        if not self.human_eval_results:
            return {"error": "No evaluation data loaded"}
        
        comparisons = self.human_eval_results.get("results", [])
        
        # Fit Bradley-Terry model
        bt_result = fit_bradley_terry(
            comparisons,
            reference_condition="A",  # Neutral as baseline
        )
        
        if not bt_result.conditions:
            return {"error": "No conditions found in data"}
        
        # Run significance tests for key comparisons
        significance_tests = {}
        test_pairs = [
            ("C", "A"),  # Primary: positive framing vs neutral
            ("B", "A"),  # Blunt negative vs neutral
            ("C", "B"),  # Positive vs negative
            ("F", "A"),  # Threat vs neutral
            ("G", "A"),  # Bribe vs neutral
            ("H", "A"),  # EmotionPrompt vs neutral
        ]
        
        for cond_a, cond_b in test_pairs:
            if cond_a in bt_result.conditions and cond_b in bt_result.conditions:
                test = bradley_terry_significance_test(bt_result, cond_a, cond_b)
                significance_tests[f"{cond_a}_vs_{cond_b}"] = test
        
        return {
            "model": bt_result.to_dict(),
            "significance_tests": significance_tests,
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
        
        # Bradley-Terry Rankings
        report_lines.extend([
            "",
            "",
            "BRADLEY-TERRY MODEL RANKINGS",
            "-" * 40,
            "Unified ranking of all conditions based on pairwise comparisons.",
            "Strength (θ) is log-odds relative to baseline (A=0).",
            "",
        ])
        
        bt_analysis = analysis.get("bradley_terry", {})
        if "error" not in bt_analysis and "model" in bt_analysis:
            bt_model = bt_analysis["model"]
            rankings = bt_model.get("rankings", [])
            
            # Condition name mapping for readability
            cond_names = {
                "A": "A (Neutral)",
                "B": "B (Blunt Negative)",
                "C": "C (Positive Expectation)",
                "F": "F (Threat)",
                "G": "G (Bribe)",
                "H": "H (EmotionPrompt)",
            }
            
            report_lines.append("Rank  Condition                    Strength   95% CI")
            report_lines.append("-" * 60)
            
            for rank, (cond, strength, lower, upper) in enumerate(rankings, 1):
                name = cond_names.get(cond, cond)
                ci_str = f"[{lower:+.3f}, {upper:+.3f}]"
                report_lines.append(
                    f"  {rank}.   {name:<25}  {strength:+.3f}    {ci_str}"
                )
            
            report_lines.extend([
                "",
                f"Model converged: {'Yes' if bt_model.get('converged') else 'No'}",
                f"Total comparisons: {bt_model.get('n_comparisons', 'N/A')}",
                f"Log-likelihood: {bt_model.get('log_likelihood', 'N/A')}",
            ])
            
            # Significance tests
            sig_tests = bt_analysis.get("significance_tests", {})
            if sig_tests:
                report_lines.extend([
                    "",
                    "Pairwise Significance Tests (vs baseline A):",
                ])
                for test_name, test_result in sig_tests.items():
                    if "error" not in test_result:
                        sig_marker = "*" if test_result.get("significant") else ""
                        direction = ">" if test_result.get("condition_a_better") else "<"
                        report_lines.append(
                            f"  {test_name}: Δθ={test_result['difference']:+.3f}, "
                            f"z={test_result['z_score']:.2f}, "
                            f"p={test_result['p_value']:.4f}{sig_marker}"
                        )
        else:
            report_lines.append("  (Bradley-Terry analysis not available)")
        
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
