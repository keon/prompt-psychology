#!/usr/bin/env python3
"""
Script to refill missing tasks for a model's results.

This script:
1. Loads the task suite to get all task prompts
2. Loads existing results for a model
3. Identifies missing tasks by comparing prompts
4. Generates only the missing tasks
5. Merges results back into the existing file

Usage:
    python scripts/refill_missing_tasks.py claude-sonnet-4-5-20250929 --tasks 40 --verbose
"""

import argparse
import json
import sys
from pathlib import Path
from datetime import datetime, timezone

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import AVAILABLE_MODELS, ModelConfig, CONFIG
from generation.pipeline import GenerationPipeline, TaskTrialResult
from tasks import load_all_tasks


def find_latest_results(output_dir: Path) -> Path | None:
    """Find the most recent results file."""
    results_files = sorted(output_dir.glob("results_*.json"))
    if results_files:
        return results_files[-1]
    return None


def load_existing_results(path: Path) -> tuple[dict, list[dict]]:
    """Load existing results and return (full_data, results_list)."""
    with open(path) as f:
        data = json.load(f)
    return data, data.get("results", [])


def get_existing_prompts(results: list[dict]) -> set[str]:
    """Get set of task prompts that already have results."""
    return {r["task_prompt"] for r in results if r.get("task_prompt")}


def main():
    parser = argparse.ArgumentParser(description="Refill missing tasks for a model")
    parser.add_argument("model", help="Model key (e.g., claude-sonnet-4-5-20250929)")
    parser.add_argument("--tasks", type=int, default=40, help="Tasks per category")
    parser.add_argument("--verbose", action="store_true", help="Verbose output")
    parser.add_argument("--dry-run", action="store_true", help="Don't actually generate")
    args = parser.parse_args()
    
    # Validate model
    if args.model not in AVAILABLE_MODELS:
        print(f"Error: Unknown model '{args.model}'")
        print(f"Available: {list(AVAILABLE_MODELS.keys())}")
        return 1
    
    spec = AVAILABLE_MODELS[args.model]
    model_config = ModelConfig.from_spec(spec)
    
    # Find existing results
    output_dir = Path("data/generations") / spec.model_name.replace("/", "_").replace(":", "_")
    latest_results = find_latest_results(output_dir)
    
    if not latest_results:
        print(f"No existing results found in {output_dir}")
        print("Run generate-multi first to create initial results.")
        return 1
    
    print(f"Loading existing results: {latest_results}")
    full_data, existing_results = load_existing_results(latest_results)
    existing_prompts = get_existing_prompts(existing_results)
    print(f"Existing tasks: {len(existing_results)}")
    
    # Load task suite
    print(f"\nLoading task suite ({args.tasks} per category)...")
    suite = load_all_tasks(tasks_per_category=args.tasks)
    all_tasks = suite.get_all_tasks()
    print(f"Total tasks in suite: {len(all_tasks)}")
    
    # Find missing tasks
    missing_tasks = []
    for task in all_tasks:
        if task.prompt not in existing_prompts:
            missing_tasks.append(task)
    
    print(f"\nMissing tasks: {len(missing_tasks)}")
    
    if not missing_tasks:
        print("All tasks already completed!")
        return 0
    
    # Show breakdown by category
    from collections import Counter
    missing_cats = Counter(t.category for t in missing_tasks)
    print("\nMissing by category:")
    for cat, count in sorted(missing_cats.items()):
        print(f"  {cat}: {count}")
    
    if args.verbose:
        print("\nMissing task prompts:")
        for i, task in enumerate(missing_tasks, 1):
            prompt_preview = task.prompt[:60] + "..." if len(task.prompt) > 60 else task.prompt
            print(f"  {i}. [{task.category}] {prompt_preview}")
    
    if args.dry_run:
        print("\n[DRY RUN] Would generate these tasks. Use without --dry-run to execute.")
        return 0
    
    # Create pipeline and generate missing tasks
    print(f"\nGenerating {len(missing_tasks)} missing tasks...")
    pipeline = GenerationPipeline(
        config=model_config,
        conditions=CONFIG.conditions,
        seeds_per_condition=model_config.seeds_per_condition,
        output_dir=output_dir,
    )
    
    new_results = []
    for i, task in enumerate(missing_tasks, 1):
        print(f"Processing {i}/{len(missing_tasks)}: {task.id} ({task.category})")
        try:
            result = pipeline.run_task(task, verbose=args.verbose)
            new_results.append(result)
            
            # Save checkpoint every 5 tasks
            if i % 5 == 0:
                _save_merged_results(full_data, existing_results, new_results, latest_results)
                print(f"  Checkpoint saved ({len(existing_results) + len(new_results)} total)")
        except Exception as e:
            print(f"  Error: {e}")
            continue
    
    # Final save
    if new_results:
        _save_merged_results(full_data, existing_results, new_results, latest_results)
        print(f"\nCompleted! Total tasks: {len(existing_results) + len(new_results)}")
    else:
        print("\nNo new tasks were generated.")
    
    return 0


def _save_merged_results(
    full_data: dict,
    existing_results: list[dict],
    new_results: list[TaskTrialResult],
    output_path: Path
):
    """Merge new results with existing and save."""
    # Convert new results to dicts
    new_dicts = [r.to_dict() for r in new_results]
    
    # Merge
    all_results = existing_results + new_dicts
    
    # Update full data
    full_data["results"] = all_results
    full_data["timestamp"] = datetime.now(timezone.utc).isoformat()
    full_data["statistics"]["total_tasks"] = len(all_results)
    
    # Update category counts
    from collections import Counter
    cats = Counter(r["task_category"] for r in all_results)
    full_data["statistics"]["tasks_by_category"] = dict(cats)
    
    # Save
    with open(output_path, "w") as f:
        json.dump(full_data, f, indent=2)


if __name__ == "__main__":
    sys.exit(main())
