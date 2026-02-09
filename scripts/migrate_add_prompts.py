#!/usr/bin/env python3
"""
Migration script to add task_prompt to existing results.

This script:
1. Loads existing results that don't have task_prompt stored
2. Loads all task definitions from the task modules
3. Matches results to prompts based on category and order
4. Saves updated results with task_prompt included

Usage:
    python scripts/migrate_add_prompts.py data/generations/gpt-5.2-2025-12-11/results_20260204_000712.json
"""

import json
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from tasks import load_all_tasks


def load_results(path: Path) -> dict:
    """Load results from JSON file."""
    with open(path) as f:
        return json.load(f)


def save_results(data: dict, path: Path):
    """Save results to JSON file."""
    # Create backup
    backup_path = path.with_suffix('.json.bak')
    if path.exists():
        import shutil
        shutil.copy(path, backup_path)
        print(f"Backup saved to: {backup_path}")
    
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)
    print(f"Updated results saved to: {path}")


def get_all_prompts_by_category(tasks_per_category: int = 40) -> dict[str, list[str]]:
    """Load all task prompts grouped by category."""
    suite = load_all_tasks(tasks_per_category=tasks_per_category)
    
    prompts_by_category: dict[str, list[str]] = {}
    for task in suite.get_all_tasks():
        if task.category not in prompts_by_category:
            prompts_by_category[task.category] = []
        prompts_by_category[task.category].append(task.prompt)
    
    return prompts_by_category


def migrate_results(input_path: str, tasks_per_category: int = 40):
    """Add task_prompt to existing results."""
    path = Path(input_path)
    
    if not path.exists():
        print(f"Error: File not found: {path}")
        return
    
    # Load existing results
    print(f"Loading results from: {path}")
    data = load_results(path)
    results = data.get("results", [])
    
    if not results:
        print("No results found in file.")
        return
    
    # Check if already migrated
    if results[0].get("task_prompt"):
        print("Results already have task_prompt stored. No migration needed.")
        return
    
    print(f"Found {len(results)} results without task_prompt")
    
    # Load all task prompts
    print("Loading task definitions...")
    prompts_by_category = get_all_prompts_by_category(tasks_per_category)
    
    # Track position within each category
    category_indices: dict[str, int] = {}
    
    # Update results with prompts
    updated_count = 0
    skipped_count = 0
    
    for result in results:
        category = result.get("task_category")
        
        if category not in prompts_by_category:
            print(f"Warning: Unknown category '{category}', skipping...")
            skipped_count += 1
            continue
        
        # Get the next prompt for this category
        if category not in category_indices:
            category_indices[category] = 0
        
        idx = category_indices[category]
        prompts = prompts_by_category[category]
        
        if idx >= len(prompts):
            print(f"Warning: No more prompts for category '{category}' (index {idx}), skipping...")
            skipped_count += 1
            continue
        
        # Assign the prompt
        result["task_prompt"] = prompts[idx]
        category_indices[category] = idx + 1
        updated_count += 1
    
    print(f"\nMigration summary:")
    print(f"  Updated: {updated_count}")
    print(f"  Skipped: {skipped_count}")
    
    if updated_count > 0:
        # Save updated results
        save_results(data, path)
        print("\nMigration complete!")
        print("You can now run generate-multi without --overwrite to append condition H.")
    else:
        print("\nNo results were updated.")


def main():
    if len(sys.argv) < 2:
        print("Usage: python scripts/migrate_add_prompts.py <results_file.json> [tasks_per_category]")
        print("\nExample:")
        print("  python scripts/migrate_add_prompts.py data/generations/gpt-5.2-2025-12-11/results_20260204_000712.json")
        sys.exit(1)
    
    input_path = sys.argv[1]
    tasks_per_category = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    
    migrate_results(input_path, tasks_per_category)


if __name__ == "__main__":
    main()
