"""
Configuration for the Psychology-Framed Feedback Experiment.

Pre-registration: All settings here should be locked before running the experiment.
"""

import os
from dataclasses import dataclass, field
from typing import Literal
from dotenv import load_dotenv

load_dotenv()

Provider = Literal["openai", "anthropic", "google"]


@dataclass
class ModelSpec:
    """Specification for a single model to test."""
    provider: Provider
    model_name: str
    display_name: str | None = None  # Human-readable name for reports
    
    def __post_init__(self):
        if self.display_name is None:
            self.display_name = self.model_name


# Pre-configured models for testing
AVAILABLE_MODELS = {
    # OpenAI models
    "gpt-5.2-2025-12-11": ModelSpec("openai", "gpt-5.2-2025-12-11", "GPT-5.2"),
    "gpt-5-mini": ModelSpec("openai", "gpt-5-mini", "GPT 5 Mini"),
    "o3-mini": ModelSpec("openai", "o3-mini", "o3 Mini"),
    
    # Anthropic models
    "claude-sonnet-4-5-20250929": ModelSpec("anthropic", "claude-sonnet-4-5-20250929", "Claude Sonnet 4.5"),
    "claude-haiku-4-5-20250929": ModelSpec("anthropic", "claude-haiku-4-5-20251001", "Claude Haiku 4.5"),
    "claude-opus-4-5-20250929": ModelSpec("anthropic", "claude-opus-4-5-20251101", "Claude Opus 4.5"),

    # Google models
    "gemini-3.0-flash": ModelSpec("google", "gemini-flash-latest", "Gemini 3.0 Flash"),
    "gemini-3.0-pro": ModelSpec("google", "gemini-pro-latest", "Gemini 3.0 Pro"),
    "gemini-2.5-flash": ModelSpec("google", "gemini-2.5-flash-latest", "Gemini 2.5 Flash"),
}

# Default models to test (one from each provider)
# Note: Gemini skipped for now - can be added back with: "gemini-3.0-flash"
DEFAULT_MODELS = ["gpt-5.2-2025-12-11", "claude-sonnet-4-5-20250929"]


@dataclass
class ModelConfig:
    """Model generation settings - must be identical across all conditions."""
    provider: Provider = "openai"
    model_name: str = "gpt-5.2-2025-12-11"
    temperature: float = 0.7
    top_p: float = 1.0
    max_tokens: int = 2048  # Maps to max_completion_tokens for OpenAI, max_tokens for others
    
    # Repetitions per condition per task for averaging over variability
    seeds_per_condition: int = 3
    
    @classmethod
    def from_spec(cls, spec: ModelSpec, **overrides) -> "ModelConfig":
        """Create a ModelConfig from a ModelSpec."""
        return cls(
            provider=spec.provider,
            model_name=spec.model_name,
            **overrides
        )


@dataclass
class ExperimentConfig:
    """Main experiment configuration."""
    
    # Experiment identification
    experiment_id: str = "psych_feedback_v2"
    
    # Sample size
    tasks_per_category: int = 40  # Total: 40 * 5 = 200 tasks
    
    # Models to test (keys from AVAILABLE_MODELS or custom ModelSpec)
    # Default: one model from each provider for cross-provider comparison
    models_to_test: list[str] = field(default_factory=lambda: DEFAULT_MODELS.copy())
    
    # Conditions to run
    # A: Neutral (control), B: Blunt negative, C: Psychology-framed
    # D: Authority/role prime, E: Incentive prime
    # F: Threat, G: Bribe (inspired by Meincke et al. 2025)
    # H: EmotionPrompt (inspired by Microsoft EmotionPrompt research)
    conditions: list[str] = field(default_factory=lambda: ["A", "B", "C", "F", "G", "H"])
    
    # Task categories
    task_categories: list[str] = field(default_factory=lambda: [
        "factual_qa",
        "math_reasoning", 
        "code_generation",
        "summarization",
        "professional_writing"
    ])
    
    # Evaluation settings
    human_raters_per_comparison: int = 3
    pairwise_comparisons: list[tuple[str, str]] = field(default_factory=lambda: [
        # Primary comparisons
        ("A", "C"),  # Psychology-framed vs neutral
        ("A", "B"),  # Blunt negative vs neutral
        ("B", "C"),  # Psychology-framed vs blunt
        # Threat/bribe comparisons (inspired by Meincke et al. 2025)
        ("A", "F"),  # Threat vs neutral
        ("A", "G"),  # Bribe vs neutral
        ("C", "F"),  # Psychology-framed vs threat
        ("C", "G"),  # Psychology-framed vs bribe
        ("F", "G"),  # Threat vs bribe
        # EmotionPrompt comparisons (inspired by Microsoft research)
        ("A", "H"),  # EmotionPrompt vs neutral
        ("C", "H"),  # EmotionPrompt vs psychology-framed
    ])
    
    # Statistical thresholds (pre-registered)
    significance_level: float = 0.05
    minimum_effect_size: float = 0.08  # 8 percentage points win rate difference
    
    # Paths
    data_dir: str = "data"
    results_dir: str = "results"
    
    # Default model settings (used when running single model)
    model: ModelConfig = field(default_factory=ModelConfig)
    
    def get_model_specs(self) -> list[ModelSpec]:
        """Get ModelSpec objects for all models to test."""
        specs = []
        for model_key in self.models_to_test:
            if model_key in AVAILABLE_MODELS:
                specs.append(AVAILABLE_MODELS[model_key])
            else:
                raise ValueError(f"Unknown model: {model_key}. Available: {list(AVAILABLE_MODELS.keys())}")
        return specs


@dataclass
class DecisionCriteria:
    """Pre-registered decision rules for accepting the claim."""
    
    # Primary criterion: C beats A by this margin in pairwise wins
    primary_win_margin: float = 0.08  # 8 percentage points
    
    # Must generalize across at least N task categories
    min_categories_with_effect: int = 2
    
    # Must replicate in a second run
    requires_replication: bool = True
    
    # Effect must be statistically significant
    p_value_threshold: float = 0.05


# Global config instance
CONFIG = ExperimentConfig()
DECISION_CRITERIA = DecisionCriteria()


def get_api_key(provider: str) -> str:
    """Get API key for the specified provider."""
    if provider == "openai":
        key = os.getenv("OPENAI_API_KEY")
        if not key:
            raise ValueError("OPENAI_API_KEY not found in environment")
        return key
    elif provider == "anthropic":
        key = os.getenv("ANTHROPIC_API_KEY")
        if not key:
            raise ValueError("ANTHROPIC_API_KEY not found in environment")
        return key
    elif provider == "google":
        key = os.getenv("GOOGLE_API_KEY")
        if not key:
            raise ValueError("GOOGLE_API_KEY not found in environment")
        return key
    else:
        raise ValueError(f"Unknown provider: {provider}")


def list_available_models() -> None:
    """Print all available models."""
    print("Available models:")
    print("-" * 60)
    for key, spec in AVAILABLE_MODELS.items():
        print(f"  {key:20} -> {spec.provider:10} {spec.model_name}")
    print()
    print(f"Default models: {DEFAULT_MODELS}")
