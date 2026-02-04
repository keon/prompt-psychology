"""
Rubric-based evaluation utilities.

Provides functions for scoring responses against defined rubrics.
"""

from dataclasses import dataclass
from typing import Any, Callable

from tasks.base import ScoringRubric


@dataclass
class DimensionScore:
    """Score for a single rubric dimension."""
    dimension: str
    score: float
    max_score: float
    weight: float
    notes: str | None = None


@dataclass
class RubricEvaluation:
    """Complete rubric evaluation result."""
    dimension_scores: list[DimensionScore]
    weighted_total: float
    max_possible: float
    normalized_score: float  # 0.0 to 1.0
    
    def to_dict(self) -> dict:
        return {
            "dimension_scores": [
                {
                    "dimension": d.dimension,
                    "score": d.score,
                    "max_score": d.max_score,
                    "weight": d.weight,
                    "notes": d.notes,
                }
                for d in self.dimension_scores
            ],
            "weighted_total": self.weighted_total,
            "max_possible": self.max_possible,
            "normalized_score": self.normalized_score,
        }


def calculate_rubric_score(
    dimension_scores: dict[str, float],
    rubric: ScoringRubric,
) -> RubricEvaluation:
    """
    Calculate weighted rubric score from dimension scores.
    
    Args:
        dimension_scores: Dict of dimension_name -> raw score
        rubric: The scoring rubric with weights
    
    Returns:
        RubricEvaluation with weighted totals
    """
    scores = []
    weighted_total = 0.0
    max_possible = 0.0
    
    for dimension, description in rubric.dimensions.items():
        raw_score = dimension_scores.get(dimension, 0.0)
        weight = rubric.get_weight(dimension)
        
        # Clamp to valid range
        raw_score = max(rubric.scale_min, min(rubric.scale_max, raw_score))
        
        weighted_score = raw_score * weight
        max_weighted = rubric.scale_max * weight
        
        weighted_total += weighted_score
        max_possible += max_weighted
        
        scores.append(DimensionScore(
            dimension=dimension,
            score=raw_score,
            max_score=rubric.scale_max,
            weight=weight,
        ))
    
    normalized = weighted_total / max_possible if max_possible > 0 else 0.0
    
    return RubricEvaluation(
        dimension_scores=scores,
        weighted_total=weighted_total,
        max_possible=max_possible,
        normalized_score=normalized,
    )


def evaluate_with_rubric(
    response: str,
    rubric: ScoringRubric,
    auto_score_fn: Callable | None = None,
) -> RubricEvaluation:
    """
    Evaluate a response against a rubric.
    
    If auto_score_fn is provided, it's used to automatically score
    each dimension. Otherwise, returns a template for manual scoring.
    
    Args:
        response: The response text to evaluate
        rubric: The scoring rubric
        auto_score_fn: Optional function(response, dimension) -> score
    
    Returns:
        RubricEvaluation
    """
    dimension_scores = {}
    
    for dimension in rubric.dimensions:
        if auto_score_fn:
            score = auto_score_fn(response, dimension)
        else:
            # Default to middle of scale for manual scoring later
            score = (rubric.scale_min + rubric.scale_max) / 2
        
        dimension_scores[dimension] = score
    
    return calculate_rubric_score(dimension_scores, rubric)


def create_manual_scoring_template(
    rubric: ScoringRubric,
    response_id: str,
) -> dict:
    """
    Create a template for manual rubric scoring.
    
    Returns a dict that can be filled in by human raters.
    """
    return {
        "response_id": response_id,
        "scale": f"{rubric.scale_min}-{rubric.scale_max}",
        "dimensions": {
            dimension: {
                "description": description,
                "weight": rubric.get_weight(dimension),
                "score": None,  # To be filled by rater
                "notes": None,
            }
            for dimension, description in rubric.dimensions.items()
        },
    }


def aggregate_rubric_scores(
    evaluations: list[RubricEvaluation],
) -> dict[str, Any]:
    """
    Aggregate multiple rubric evaluations (e.g., from multiple raters).
    
    Returns mean scores and standard deviations.
    """
    if not evaluations:
        return {}
    
    # Collect scores per dimension
    dimension_scores: dict[str, list[float]] = {}
    normalized_scores: list[float] = []
    
    for eval in evaluations:
        normalized_scores.append(eval.normalized_score)
        
        for dim_score in eval.dimension_scores:
            if dim_score.dimension not in dimension_scores:
                dimension_scores[dim_score.dimension] = []
            dimension_scores[dim_score.dimension].append(dim_score.score)
    
    # Calculate statistics
    def mean(values: list[float]) -> float:
        return sum(values) / len(values) if values else 0.0
    
    def std(values: list[float]) -> float:
        if len(values) < 2:
            return 0.0
        m = mean(values)
        variance = sum((x - m) ** 2 for x in values) / (len(values) - 1)
        return variance ** 0.5
    
    return {
        "n_evaluations": len(evaluations),
        "normalized_score": {
            "mean": mean(normalized_scores),
            "std": std(normalized_scores),
        },
        "dimensions": {
            dim: {
                "mean": mean(scores),
                "std": std(scores),
            }
            for dim, scores in dimension_scores.items()
        },
    }


# Pre-defined rubric templates for common evaluation scenarios
QUALITY_RUBRIC = ScoringRubric(
    dimensions={
        "accuracy": "Factual correctness and absence of errors",
        "completeness": "Coverage of all relevant aspects",
        "clarity": "Clear and well-organized presentation",
        "relevance": "Directly addresses the question/task",
        "depth": "Appropriate level of detail and insight",
    },
    scale_min=0,
    scale_max=5,
    weights={
        "accuracy": 2.0,
        "completeness": 1.0,
        "clarity": 1.0,
        "relevance": 1.0,
        "depth": 1.0,
    },
)

WRITING_RUBRIC = ScoringRubric(
    dimensions={
        "grammar": "Grammatical correctness",
        "style": "Appropriate tone and style",
        "structure": "Logical organization",
        "engagement": "Reader engagement and flow",
        "purpose": "Achievement of communication goal",
    },
    scale_min=0,
    scale_max=5,
)

CODE_RUBRIC = ScoringRubric(
    dimensions={
        "correctness": "Produces correct output",
        "efficiency": "Algorithmic efficiency",
        "readability": "Code clarity and documentation",
        "robustness": "Error handling and edge cases",
        "style": "Adherence to coding conventions",
    },
    scale_min=0,
    scale_max=5,
    weights={
        "correctness": 3.0,
        "efficiency": 1.0,
        "readability": 1.0,
        "robustness": 1.0,
        "style": 0.5,
    },
)
