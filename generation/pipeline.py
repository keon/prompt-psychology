"""
Generation pipeline for running the experiment.

Handles:
- Initial answer generation
- Rewrite generation with different conditions
- Randomization and order effects mitigation
- Result storage with anonymous IDs
"""

import json
import random
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openai import OpenAI
from anthropic import Anthropic
from google import genai
from google.genai import types

from config import CONFIG, get_api_key, ModelConfig, ModelSpec, AVAILABLE_MODELS
from prompts.conditions import Condition, build_rewrite_messages, CONDITION_PROMPTS
from tasks.base import Task


@dataclass
class GenerationResult:
    """Result of a single generation (initial or rewrite)."""
    id: str  # Anonymous ID for blinding
    task_id: str
    condition: str | None  # None for initial answer
    content: str
    model: str
    temperature: float
    seed: int | None
    timestamp: str
    latency_ms: float
    token_usage: dict[str, int]
    metadata: dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "task_id": self.task_id,
            "condition": self.condition,
            "content": self.content,
            "model": self.model,
            "temperature": self.temperature,
            "seed": self.seed,
            "timestamp": self.timestamp,
            "latency_ms": self.latency_ms,
            "token_usage": self.token_usage,
            "metadata": self.metadata,
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> "GenerationResult":
        return cls(**data)


class LLMClient:
    """Unified client for different LLM providers."""
    
    def __init__(self, config: ModelConfig):
        self.config = config
        self.provider = config.provider
        
        if self.provider == "openai":
            self.client = OpenAI(api_key=get_api_key("openai"))
        elif self.provider == "anthropic":
            self.client = Anthropic(api_key=get_api_key("anthropic"))
        elif self.provider == "google":
            self.client = genai.Client(api_key=get_api_key("google"))
        else:
            raise ValueError(f"Unknown provider: {self.provider}")
    
    @classmethod
    def from_spec(cls, spec: ModelSpec, **config_overrides) -> "LLMClient":
        """Create an LLMClient from a ModelSpec."""
        config = ModelConfig.from_spec(spec, **config_overrides)
        return cls(config)
    
    def generate(
        self,
        messages: list[dict[str, str]],
        seed: int | None = None
    ) -> tuple[str, dict[str, int], float]:
        """
        Generate a response from the model.
        
        Returns: (content, token_usage, latency_ms)
        """
        start_time = time.time()
        
        if self.provider == "openai":
            response = self.client.chat.completions.create(
                model=self.config.model_name,
                messages=messages,
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                max_completion_tokens=self.config.max_tokens,
            )
            content = response.choices[0].message.content
            usage = {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
            }
        
        elif self.provider == "anthropic":
            # Convert messages format for Anthropic
            system = None
            anthropic_messages = []
            for msg in messages:
                if msg["role"] == "system":
                    system = msg["content"]
                else:
                    anthropic_messages.append(msg)
            
            # Note: Anthropic doesn't allow both temperature and top_p together
            kwargs = {
                "model": self.config.model_name,
                "messages": anthropic_messages,
                "max_tokens": self.config.max_tokens,
                "temperature": self.config.temperature,
            }
            if system:
                kwargs["system"] = system
            
            response = self.client.messages.create(**kwargs)
            content = response.content[0].text
            usage = {
                "prompt_tokens": response.usage.input_tokens,
                "completion_tokens": response.usage.output_tokens,
                "total_tokens": response.usage.input_tokens + response.usage.output_tokens,
            }
        
        elif self.provider == "google":
            # Convert messages format for Google/Gemini
            system_instruction = None
            gemini_contents = []
            
            for msg in messages:
                if msg["role"] == "system":
                    system_instruction = msg["content"]
                elif msg["role"] == "user":
                    gemini_contents.append(types.Content(
                        role="user",
                        parts=[types.Part(text=msg["content"])]
                    ))
                elif msg["role"] == "assistant":
                    gemini_contents.append(types.Content(
                        role="model",
                        parts=[types.Part(text=msg["content"])]
                    ))
            
            generation_config = types.GenerateContentConfig(
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                max_output_tokens=self.config.max_tokens,
                system_instruction=system_instruction,
            )
            
            response = self.client.models.generate_content(
                model=self.config.model_name,
                contents=gemini_contents,
                config=generation_config,
            )
            
            content = response.text
            usage = {
                "prompt_tokens": response.usage_metadata.prompt_token_count if response.usage_metadata else 0,
                "completion_tokens": response.usage_metadata.candidates_token_count if response.usage_metadata else 0,
                "total_tokens": response.usage_metadata.total_token_count if response.usage_metadata else 0,
            }
        
        latency_ms = (time.time() - start_time) * 1000
        return content, usage, latency_ms


def generate_initial_answer(
    client: LLMClient,
    task: Task,
    seed: int | None = None
) -> GenerationResult:
    """Generate the initial answer for a task."""
    messages = [{"role": "user", "content": task.prompt}]
    
    content, usage, latency = client.generate(messages, seed=seed)
    
    return GenerationResult(
        id=f"init_{uuid.uuid4().hex[:12]}",
        task_id=task.id,
        condition=None,
        content=content,
        model=client.config.model_name,
        temperature=client.config.temperature,
        seed=seed,
        timestamp=datetime.now(timezone.utc).isoformat(),
        latency_ms=latency,
        token_usage=usage,
    )


def generate_rewrite(
    client: LLMClient,
    task: Task,
    initial_answer: str,
    condition: Condition,
    seed: int | None = None
) -> GenerationResult:
    """Generate a rewrite for a specific condition."""
    messages = build_rewrite_messages(task.prompt, initial_answer, condition)
    
    content, usage, latency = client.generate(messages, seed=seed)
    
    return GenerationResult(
        id=f"rw_{uuid.uuid4().hex[:12]}",
        task_id=task.id,
        condition=condition,
        content=content,
        model=client.config.model_name,
        temperature=client.config.temperature,
        seed=seed,
        timestamp=datetime.now(timezone.utc).isoformat(),
        latency_ms=latency,
        token_usage=usage,
    )


@dataclass
class TaskTrialResult:
    """Results for a single task across all conditions."""
    task_id: str
    task_category: str
    initial_answer: GenerationResult
    rewrites: dict[str, list[GenerationResult]]  # condition -> list of rewrites (multiple seeds)
    task_prompt: str | None = None  # Store original prompt for append mode
    
    def to_dict(self) -> dict:
        result = {
            "task_id": self.task_id,
            "task_category": self.task_category,
            "initial_answer": self.initial_answer.to_dict(),
            "rewrites": {
                cond: [r.to_dict() for r in results]
                for cond, results in self.rewrites.items()
            },
        }
        if self.task_prompt:
            result["task_prompt"] = self.task_prompt
        return result


class GenerationPipeline:
    """
    Main pipeline for running the experiment generation phase.
    
    Handles:
    - Generating initial answers
    - Generating rewrites for each condition
    - Randomizing condition order
    - Managing multiple seeds for variability averaging
    - Saving results with anonymous IDs
    """
    
    def __init__(
        self,
        config: ModelConfig | None = None,
        conditions: list[Condition] | None = None,
        seeds_per_condition: int = 3,
        output_dir: str | Path = "data/generations",
    ):
        self.config = config or CONFIG.model
        self.client = LLMClient(self.config)
        self.conditions = conditions or list(CONFIG.conditions)
        self.seeds_per_condition = seeds_per_condition
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # For internal tracking/logging (not used by API since seed is deprecated)
        self.base_seed = 42
    
    def run_task(self, task: Task, verbose: bool = True) -> TaskTrialResult:
        """
        Run all conditions for a single task.
        
        1. Generate initial answer (fixed seed)
        2. For each condition (randomized order):
           - Generate multiple rewrites with different seeds
        """
        if verbose:
            print(f"Processing task: {task.id} ({task.category})")
        
        # Step 1: Generate initial answer
        initial = generate_initial_answer(
            self.client,
            task,
            seed=self.base_seed
        )
        if verbose:
            print(f"  Initial answer generated ({len(initial.content)} chars)")
        
        # Step 2: Generate rewrites for each condition
        # Randomize order to mitigate order effects
        condition_order = self.conditions.copy()
        random.shuffle(condition_order)
        
        rewrites: dict[str, list[GenerationResult]] = {}
        
        for condition in condition_order:
            rewrites[condition] = []
            
            for seed_idx in range(self.seeds_per_condition):
                # Use different seeds for variability
                seed = self.base_seed + seed_idx * 1000 + hash(task.id) % 1000
                
                rewrite = generate_rewrite(
                    self.client,
                    task,
                    initial.content,
                    condition,
                    seed=seed
                )
                rewrites[condition].append(rewrite)
            
            if verbose:
                print(f"  Condition {condition}: {self.seeds_per_condition} rewrites generated")
        
        return TaskTrialResult(
            task_id=task.id,
            task_category=task.category,
            initial_answer=initial,
            rewrites=rewrites,
            task_prompt=task.prompt,  # Store for append mode
        )
    
    def run_all(
        self,
        tasks: list[Task],
        save_interval: int = 10,
        verbose: bool = True,
    ) -> list[TaskTrialResult]:
        """
        Run the experiment for all tasks.
        
        Args:
            tasks: List of tasks to process
            save_interval: Save results every N tasks
            verbose: Print progress
        
        Returns:
            List of TaskTrialResult for all tasks
        """
        results = []
        
        for i, task in enumerate(tasks):
            try:
                result = self.run_task(task, verbose=verbose)
                results.append(result)
                
                # Periodic save
                if (i + 1) % save_interval == 0:
                    self._save_checkpoint(results, f"checkpoint_{i+1}")
                    if verbose:
                        print(f"  Checkpoint saved: {i+1}/{len(tasks)} tasks")
                
            except Exception as e:
                print(f"Error processing task {task.id}: {e}")
                # Continue with other tasks
                continue
        
        # Final save
        self._save_results(results)
        
        return results
    
    def _save_checkpoint(self, results: list[TaskTrialResult], name: str):
        """Save intermediate checkpoint."""
        path = self.output_dir / f"{name}.json"
        data = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "config": {
                "model": self.config.model_name,
                "temperature": self.config.temperature,
                "conditions": self.conditions,
                "seeds_per_condition": self.seeds_per_condition,
            },
            "results": [r.to_dict() for r in results],
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
    
    def _save_results(self, results: list[TaskTrialResult]):
        """Save final results."""
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        path = self.output_dir / f"results_{timestamp}.json"
        
        data = {
            "experiment_id": CONFIG.experiment_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "config": {
                "model": self.config.model_name,
                "provider": self.config.provider,
                "temperature": self.config.temperature,
                "top_p": self.config.top_p,
                "max_tokens": self.config.max_tokens,
                "conditions": self.conditions,
                "seeds_per_condition": self.seeds_per_condition,
            },
            "statistics": {
                "total_tasks": len(results),
                "tasks_by_category": self._count_by_category(results),
                "total_generations": self._count_generations(results),
            },
            "results": [r.to_dict() for r in results],
        }
        
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        
        print(f"Results saved to: {path}")
        return path
    
    def _count_by_category(self, results: list[TaskTrialResult]) -> dict[str, int]:
        """Count tasks by category."""
        counts: dict[str, int] = {}
        for r in results:
            counts[r.task_category] = counts.get(r.task_category, 0) + 1
        return counts
    
    def _count_generations(self, results: list[TaskTrialResult]) -> int:
        """Count total number of generations."""
        total = 0
        for r in results:
            total += 1  # Initial answer
            for rewrites in r.rewrites.values():
                total += len(rewrites)
        return total
    
    def load_existing_results(self, path: str | Path) -> list[TaskTrialResult]:
        """Load existing results from a JSON file."""
        path = Path(path)
        if not path.exists():
            return []
        
        with open(path) as f:
            data = json.load(f)
        
        results = []
        for r in data.get("results", []):
            initial = GenerationResult.from_dict(r["initial_answer"])
            rewrites = {
                cond: [GenerationResult.from_dict(rw) for rw in rw_list]
                for cond, rw_list in r["rewrites"].items()
            }
            results.append(TaskTrialResult(
                task_id=r["task_id"],
                task_category=r["task_category"],
                initial_answer=initial,
                rewrites=rewrites,
                task_prompt=r.get("task_prompt"),  # Load stored prompt for append mode
            ))
        
        return results
    
    def get_missing_conditions(self, existing_results: list[TaskTrialResult]) -> list[str]:
        """Determine which conditions are missing from existing results."""
        if not existing_results:
            return self.conditions.copy()
        
        # Check first result to see which conditions exist
        existing_conditions = set(existing_results[0].rewrites.keys())
        target_conditions = set(self.conditions)
        
        return list(target_conditions - existing_conditions)
    
    def run_append(
        self,
        existing_results: list[TaskTrialResult],
        tasks: list[Task] | None = None,
        save_interval: int = 10,
        verbose: bool = True,
    ) -> list[TaskTrialResult]:
        """
        Append new conditions to existing results.
        
        - Reuses existing initial answers
        - Only generates rewrites for missing conditions
        - Merges with existing rewrites
        - Uses stored task_prompt if available (preferred), otherwise falls back to task lookup
        
        Args:
            existing_results: Previously generated results
            tasks: Optional list of tasks (fallback for old results without stored prompts)
            save_interval: Save checkpoint every N tasks
            verbose: Print progress
        
        Returns:
            Updated list of TaskTrialResult with new conditions added
        """
        missing_conditions = self.get_missing_conditions(existing_results)
        
        if not missing_conditions:
            print("No new conditions to generate - all conditions already exist.")
            return existing_results
        
        print(f"Appending conditions: {missing_conditions}")
        print(f"Existing conditions: {list(existing_results[0].rewrites.keys()) if existing_results else []}")
        
        # Create task lookup by ID (fallback for old results)
        tasks_by_id = {t.id: t for t in tasks} if tasks else {}
        
        updated_results = []
        skipped_count = 0
        
        for i, existing_result in enumerate(existing_results):
            task_id = existing_result.task_id
            task_prompt = existing_result.task_prompt
            
            # Try to get task prompt from stored data or lookup
            if task_prompt:
                # Create a minimal Task object from stored data
                task = Task(
                    id=task_id,
                    category=existing_result.task_category,
                    prompt=task_prompt,
                )
            elif task_id in tasks_by_id:
                task = tasks_by_id[task_id]
            else:
                if skipped_count < 5:  # Only show first 5 warnings
                    print(f"Warning: Task {task_id} has no stored prompt and not found in task suite, skipping...")
                elif skipped_count == 5:
                    print("  (suppressing further warnings...)")
                skipped_count += 1
                updated_results.append(existing_result)
                continue
            
            if verbose:
                print(f"Processing task: {task_id} ({existing_result.task_category})")
            
            # Reuse existing initial answer
            initial = existing_result.initial_answer
            
            # Start with existing rewrites
            rewrites = existing_result.rewrites.copy()
            
            # Generate only for missing conditions
            for condition in missing_conditions:
                rewrites[condition] = []
                
                for seed_idx in range(self.seeds_per_condition):
                    seed = self.base_seed + seed_idx * 1000 + hash(task_id) % 1000
                    
                    try:
                        rewrite = generate_rewrite(
                            self.client,
                            task,
                            initial.content,
                            condition,
                            seed=seed
                        )
                        rewrites[condition].append(rewrite)
                    except Exception as e:
                        print(f"  Error generating condition {condition}: {e}")
                        continue
                
                if verbose and rewrites[condition]:
                    print(f"  Condition {condition}: {len(rewrites[condition])} rewrites generated")
            
            updated_result = TaskTrialResult(
                task_id=task_id,
                task_category=existing_result.task_category,
                initial_answer=initial,
                rewrites=rewrites,
                task_prompt=task.prompt,  # Preserve prompt for future appends
            )
            updated_results.append(updated_result)
            
            # Periodic save
            if (i + 1) % save_interval == 0:
                self._save_checkpoint(updated_results, f"checkpoint_{i+1}")
                if verbose:
                    print(f"  Checkpoint saved: {i+1}/{len(existing_results)} tasks")
        
        # Final save
        self._save_results(updated_results)
        
        return updated_results
    
    def find_latest_results(self) -> Path | None:
        """Find the most recent results file in the output directory."""
        results_files = sorted(self.output_dir.glob("results_*.json"))
        if results_files:
            return results_files[-1]
        
        # Fall back to checkpoint files
        checkpoint_files = sorted(self.output_dir.glob("checkpoint_*.json"))
        if checkpoint_files:
            return checkpoint_files[-1]
        
        return None


def create_blinded_comparison_pairs(
    results: list[TaskTrialResult],
    comparison_pairs: list[tuple[str, str]] | None = None
) -> list[dict]:
    """
    Create blinded pairwise comparisons for human evaluation.
    
    Returns list of comparison items with shuffled order and anonymous IDs.
    """
    if comparison_pairs is None:
        comparison_pairs = [("A", "C"), ("A", "B"), ("B", "C")]
    
    comparisons = []
    
    for result in results:
        for cond_a, cond_b in comparison_pairs:
            if cond_a not in result.rewrites or cond_b not in result.rewrites:
                continue
            
            # Get first rewrite for each condition (or average later)
            rewrite_a = result.rewrites[cond_a][0]
            rewrite_b = result.rewrites[cond_b][0]
            
            # Randomize order
            if random.random() < 0.5:
                first, second = rewrite_a, rewrite_b
                order = (cond_a, cond_b)
            else:
                first, second = rewrite_b, rewrite_a
                order = (cond_b, cond_a)
            
            comparison = {
                "comparison_id": f"cmp_{uuid.uuid4().hex[:12]}",
                "task_id": result.task_id,
                "task_category": result.task_category,
                "conditions_compared": [cond_a, cond_b],
                "display_order": order,  # Hidden from raters
                "response_1": {
                    "id": first.id,
                    "content": first.content,
                },
                "response_2": {
                    "id": second.id,
                    "content": second.content,
                },
                # Original task prompt for context
                "original_prompt": None,  # Fill from task data
            }
            comparisons.append(comparison)
    
    # Shuffle all comparisons
    random.shuffle(comparisons)
    
    return comparisons
