"""
LLM-as-a-Judge evaluation for automated pairwise comparisons.

Uses a language model to perform blinded evaluation of response pairs,
replacing human raters while maintaining the same experimental protocol.
"""

import json
import random
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from openai import OpenAI
from anthropic import Anthropic
from google import genai
from google.genai import types

from config import get_api_key


@dataclass
class ModelJudgment:
    """Result of a model judge evaluation."""
    comparison_id: str
    judge_model: str
    judge_id: str  # Unique ID for this judge instance (like rater_id)
    task_id: str
    
    # Blinded judgments
    winner: Literal["response_1", "response_2", "tie"]
    more_accurate: Literal["response_1", "response_2", "tie"]
    clearer: Literal["response_1", "response_2", "tie"]
    
    # Confidence
    confidence: Literal["low", "medium", "high"]
    
    # Judge's reasoning (for debugging/analysis)
    reasoning: str
    
    # Metadata
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    latency_ms: float = 0.0
    
    def to_dict(self) -> dict:
        return {
            "comparison_id": self.comparison_id,
            "judge_model": self.judge_model,
            "judge_id": self.judge_id,
            "rater_id": self.judge_id,  # Alias for compatibility with human eval analysis
            "task_id": self.task_id,
            "winner": self.winner,
            "more_accurate": self.more_accurate,
            "clearer": self.clearer,
            "confidence": self.confidence,
            "reasoning": self.reasoning,
            "timestamp": self.timestamp,
            "latency_ms": self.latency_ms,
        }


# System prompt for the judge model
JUDGE_SYSTEM_PROMPT = """You are an expert evaluator assessing the quality of AI-generated responses. You will be shown an original task/question and two different responses (Response A and Response B).

Your job is to evaluate which response is better based on:
1. **Overall Quality**: Which response better addresses the task?
2. **Accuracy**: Which response is more factually correct and free of errors?
3. **Clarity**: Which response is clearer and better organized?

IMPORTANT RULES:
- Evaluate ONLY the content of the responses, not their length or style preferences
- Be objective and consistent in your judgments
- If responses are genuinely equal in quality, you may select "tie"
- Provide brief reasoning for your choices

You must respond in valid JSON format with this exact structure:
{
    "reasoning": "Brief explanation of your evaluation (2-3 sentences)",
    "winner": "A" | "B" | "tie",
    "more_accurate": "A" | "B" | "tie",
    "clearer": "A" | "B" | "tie",
    "confidence": "low" | "medium" | "high"
}"""


def build_judge_prompt(
    original_prompt: str,
    response_1: str,
    response_2: str,
) -> str:
    """Build the evaluation prompt for the judge model."""
    return f"""## Original Task
{original_prompt}

---

## Response A
{response_1}

---

## Response B
{response_2}

---

Please evaluate these two responses and provide your judgment in JSON format."""


def parse_judge_response(response_text: str) -> dict | None:
    """Parse the judge's JSON response."""
    # Try to extract JSON from the response
    try:
        # First, try direct JSON parse
        return json.loads(response_text)
    except json.JSONDecodeError:
        pass
    
    # Try to find JSON block in markdown
    import re
    json_match = re.search(r'```(?:json)?\s*([\s\S]*?)```', response_text)
    if json_match:
        try:
            return json.loads(json_match.group(1))
        except json.JSONDecodeError:
            pass
    
    # Try to find JSON object pattern
    json_match = re.search(r'\{[\s\S]*\}', response_text)
    if json_match:
        try:
            return json.loads(json_match.group(0))
        except json.JSONDecodeError:
            pass
    
    return None


class ModelJudge:
    """
    LLM-based judge for pairwise comparison evaluation.
    
    Supports multiple judge instances (like multiple raters) by using
    different seeds or slight prompt variations for diversity.
    """
    
    def __init__(
        self,
        provider: Literal["openai", "anthropic", "google"] = "openai",
        model_name: str = "gpt-5.2-2025-12-11",
        temperature: float = 0.3,  # Lower temperature for more consistent judgments
        num_judges: int = 3,  # Number of independent judgments per comparison
    ):
        self.provider = provider
        self.model_name = model_name
        self.temperature = temperature
        self.num_judges = num_judges
        
        if provider == "openai":
            self.client = OpenAI(api_key=get_api_key("openai"))
        elif provider == "anthropic":
            self.client = Anthropic(api_key=get_api_key("anthropic"))
        elif provider == "google":
            self.client = genai.Client(api_key=get_api_key("google"))
        else:
            raise ValueError(f"Unknown provider: {provider}")
    
    def _call_model(
        self,
        prompt: str,
        seed: int | None = None,
    ) -> tuple[str, float]:
        """Call the judge model and return response + latency."""
        start_time = time.time()
        
        if self.provider == "openai":
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=self.temperature,
                max_completion_tokens=1024,
                response_format={"type": "json_object"},
            )
            content = response.choices[0].message.content
        
        elif self.provider == "anthropic":
            response = self.client.messages.create(
                model=self.model_name,
                system=JUDGE_SYSTEM_PROMPT,
                messages=[
                    {"role": "user", "content": prompt},
                ],
                temperature=self.temperature,
                max_tokens=1024,
            )
            content = response.content[0].text
        
        elif self.provider == "google":
            # Combine system prompt and user prompt for Gemini
            full_prompt = f"{JUDGE_SYSTEM_PROMPT}\n\n---\n\n{prompt}"
            
            generation_config = types.GenerateContentConfig(
                temperature=self.temperature,
                max_output_tokens=1024,
                response_mime_type="application/json",
            )
            
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=full_prompt,
                config=generation_config,
            )
            content = response.text
        
        latency = (time.time() - start_time) * 1000
        return content, latency
    
    def judge_pair(
        self,
        comparison_id: str,
        task_id: str,
        original_prompt: str,
        response_1: str,
        response_2: str,
        judge_index: int = 0,
    ) -> ModelJudgment | None:
        """
        Get a single judgment for a response pair.
        
        Args:
            comparison_id: Unique ID for this comparison
            task_id: ID of the original task
            original_prompt: The original task/question
            response_1: First response (displayed as "A")
            response_2: Second response (displayed as "B")
            judge_index: Index for this judge instance (affects seed)
        
        Returns:
            ModelJudgment or None if parsing failed
        """
        prompt = build_judge_prompt(original_prompt, response_1, response_2)
        
        # Use different seeds for different judge instances
        seed = 42 + judge_index * 1000 if self.provider == "openai" else None
        
        try:
            response_text, latency = self._call_model(prompt, seed=seed)
            parsed = parse_judge_response(response_text)
            
            if not parsed:
                print(f"Warning: Could not parse judge response for {comparison_id}")
                return None
            
            # Map A/B to response_1/response_2
            def map_choice(choice: str) -> str:
                if choice == "A":
                    return "response_1"
                elif choice == "B":
                    return "response_2"
                else:
                    return "tie"
            
            return ModelJudgment(
                comparison_id=comparison_id,
                judge_model=self.model_name,
                judge_id=f"judge_{self.model_name}_{judge_index}",
                task_id=task_id,
                winner=map_choice(parsed.get("winner", "tie")),
                more_accurate=map_choice(parsed.get("more_accurate", "tie")),
                clearer=map_choice(parsed.get("clearer", "tie")),
                confidence=parsed.get("confidence", "medium"),
                reasoning=parsed.get("reasoning", ""),
                latency_ms=latency,
            )
        
        except Exception as e:
            print(f"Error judging {comparison_id}: {e}")
            return None
    
    def judge_pair_multi(
        self,
        comparison_id: str,
        task_id: str,
        original_prompt: str,
        response_1: str,
        response_2: str,
    ) -> list[ModelJudgment]:
        """
        Get multiple independent judgments for a response pair.
        
        Returns list of judgments from num_judges independent judge instances.
        """
        judgments = []
        
        for i in range(self.num_judges):
            judgment = self.judge_pair(
                comparison_id=comparison_id,
                task_id=task_id,
                original_prompt=original_prompt,
                response_1=response_1,
                response_2=response_2,
                judge_index=i,
            )
            if judgment:
                judgments.append(judgment)
        
        return judgments


class ModelEvaluation:
    """
    Manager for model-based evaluation of all comparison pairs.
    """
    
    def __init__(
        self,
        judge: ModelJudge | None = None,
        output_dir: str | Path = "data/model_eval",
    ):
        self.judge = judge or ModelJudge()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.results: list[dict] = []
    
    def evaluate_all(
        self,
        comparison_items: list[dict],
        verbose: bool = True,
    ) -> dict:
        """
        Evaluate all comparison pairs using the model judge.
        
        Args:
            comparison_items: List of comparison items with:
                - comparison_id
                - task_id
                - task_category
                - original_prompt
                - response_1: {id, content}
                - response_2: {id, content}
                - _condition_1, _condition_2 (hidden)
                - _display_order (hidden)
            verbose: Print progress
        
        Returns:
            Results dictionary with all judgments
        """
        all_judgments = []
        
        for i, item in enumerate(comparison_items):
            if verbose:
                print(f"Evaluating {i+1}/{len(comparison_items)}: {item['comparison_id']}")
            
            # Get multiple judgments
            judgments = self.judge.judge_pair_multi(
                comparison_id=item["comparison_id"],
                task_id=item["task_id"],
                original_prompt=item.get("original_prompt", ""),
                response_1=item["response_1"]["content"],
                response_2=item["response_2"]["content"],
            )
            
            # Store with metadata for analysis
            result = {
                "comparison_id": item["comparison_id"],
                "task_id": item["task_id"],
                "task_category": item.get("task_category", "unknown"),
                "conditions_compared": (
                    item.get("_condition_1"),
                    item.get("_condition_2"),
                ),
                "display_order": item.get("_display_order"),
                "num_ratings": len(judgments),
                "ratings": [j.to_dict() for j in judgments],
            }
            all_judgments.append(result)
            
            # Periodic save
            if (i + 1) % 10 == 0:
                self._save_checkpoint(all_judgments)
        
        # Final save
        return self._save_results(all_judgments)
    
    def _save_checkpoint(self, results: list[dict]):
        """Save intermediate checkpoint."""
        path = self.output_dir / "checkpoint.json"
        with open(path, "w") as f:
            json.dump({
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "n_items": len(results),
                "results": results,
            }, f, indent=2)
    
    def _save_results(self, results: list[dict]) -> dict:
        """Save final results."""
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        path = self.output_dir / f"judgments_{timestamp}.json"
        
        data = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "judge_model": self.judge.model_name,
            "num_judges": self.judge.num_judges,
            "total_items": len(results),
            "results": results,
        }
        
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        
        print(f"Results saved to: {path}")
        return data


def run_model_evaluation(
    comparison_items_path: str | Path,
    output_dir: str | Path = "data/model_eval",
    judge_model: str = "gpt-5.2-2025-12-11",
    judge_provider: str = "openai",
    num_judges: int = 3,
    verbose: bool = True,
) -> dict:
    """
    Convenience function to run full model evaluation.
    
    Args:
        comparison_items_path: Path to comparison_items.json
        output_dir: Output directory for results
        judge_model: Model to use as judge
        judge_provider: "openai" or "anthropic"
        num_judges: Number of independent judgments per pair
        verbose: Print progress
    
    Returns:
        Results dictionary
    """
    # Load comparison items
    with open(comparison_items_path) as f:
        data = json.load(f)
    
    items = data.get("items", [])
    print(f"Loaded {len(items)} comparison items")
    
    # We need to load the full content - comparison_items.json only has IDs
    # So we need to also load the generation results
    # For now, assume items have full content
    
    # Create judge and evaluation manager
    judge = ModelJudge(
        provider=judge_provider,
        model_name=judge_model,
        num_judges=num_judges,
    )
    
    evaluation = ModelEvaluation(judge=judge, output_dir=output_dir)
    
    return evaluation.evaluate_all(items, verbose=verbose)
