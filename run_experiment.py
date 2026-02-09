#!/usr/bin/env python3
"""
Main experiment runner for the psychology-framed feedback study.

Usage:
    python run_experiment.py generate --tasks 60
    python run_experiment.py generate-multi --tasks 60 --models gpt-5.2-2025-12-11 claude-sonnet-4-5-20250929 gemini-3.0-flash
    python run_experiment.py model-eval --input data/generations/results.json
    python run_experiment.py analyze --eval-results data/model_eval/judgments.json
    python run_experiment.py full --tasks 60
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from config import (
    CONFIG, DECISION_CRITERIA, AVAILABLE_MODELS, DEFAULT_MODELS,
    ModelConfig, ModelSpec, list_available_models
)
from tasks import load_all_tasks
from prompts.conditions import CONDITION_PROMPTS, validate_conditions
from generation.pipeline import (
    GenerationPipeline,
    LLMClient,
    create_blinded_comparison_pairs,
)
from evaluation.objective import ObjectiveEvaluator
from evaluation.human_eval import (
    HumanEvaluation,
    ComparisonItem,
    create_evaluation_interface,
)
from evaluation.model_judge import ModelJudge, ModelEvaluation
from analysis.statistics import ExperimentAnalyzer


console = Console()


def cmd_generate(args):
    """Run the generation phase of the experiment."""
    console.print("[bold blue]Generation Phase[/bold blue]")
    console.print(f"Tasks per category: {args.tasks}")
    console.print(f"Conditions: {CONFIG.conditions}")
    console.print(f"Model: {CONFIG.model.model_name}")
    console.print(f"Mode: {'overwrite' if args.overwrite else 'append (default)'}")
    console.print()
    
    # Validate conditions before starting
    console.print("[yellow]Validating experimental conditions...[/yellow]")
    validate_conditions()
    console.print()
    
    # Load tasks
    console.print("[yellow]Loading task suite...[/yellow]")
    suite = load_all_tasks(tasks_per_category=args.tasks)
    console.print(suite.summary())
    console.print()
    
    # Get all tasks
    tasks = suite.get_all_tasks()
    
    if args.dry_run:
        console.print(f"[green]Dry run - would process {len(tasks)} tasks[/green]")
        return
    
    # Run generation pipeline
    console.print("[yellow]Starting generation...[/yellow]")
    pipeline = GenerationPipeline(
        config=CONFIG.model,
        conditions=CONFIG.conditions,
        seeds_per_condition=CONFIG.model.seeds_per_condition,
        output_dir=args.output,
    )
    
    # Check for existing results (append mode by default)
    if not args.overwrite:
        latest_results_path = pipeline.find_latest_results()
        if latest_results_path:
            console.print(f"[yellow]Found existing results: {latest_results_path}[/yellow]")
            existing_results = pipeline.load_existing_results(latest_results_path)
            missing_conditions = pipeline.get_missing_conditions(existing_results)
            
            if missing_conditions:
                console.print(f"[yellow]Missing conditions to generate: {missing_conditions}[/yellow]")
                # Check if existing results have stored prompts
                has_prompts = existing_results and existing_results[0].task_prompt is not None
                if not has_prompts:
                    console.print("[yellow]Note: Existing results don't have stored prompts (old format).[/yellow]")
                    console.print("[yellow]Use --overwrite to regenerate with prompt storage for future appends.[/yellow]")
                results = pipeline.run_append(existing_results, tasks, save_interval=10, verbose=args.verbose)
            else:
                console.print("[green]All conditions already generated. Use --overwrite to regenerate.[/green]")
                return
        else:
            console.print("[yellow]No existing results found, starting fresh...[/yellow]")
            results = pipeline.run_all(tasks, save_interval=10, verbose=args.verbose)
    else:
        console.print("[yellow]Overwrite mode: regenerating all conditions...[/yellow]")
        results = pipeline.run_all(tasks, save_interval=10, verbose=args.verbose)
    
    console.print(f"\n[green]Generation complete![/green]")
    console.print(f"Processed {len(results)} tasks")
    console.print(f"Results saved to: {args.output}")


def cmd_generate_multi(args):
    """Run the generation phase across multiple models."""
    # Determine which models to use
    if args.models:
        model_keys = args.models
    else:
        model_keys = DEFAULT_MODELS
    
    # Validate model keys
    for key in model_keys:
        if key not in AVAILABLE_MODELS:
            console.print(f"[red]Unknown model: {key}[/red]")
            console.print(f"Available: {list(AVAILABLE_MODELS.keys())}")
            return
    
    model_specs = [AVAILABLE_MODELS[k] for k in model_keys]
    
    console.print("[bold blue]Multi-Model Generation Phase[/bold blue]")
    console.print(f"Tasks per category: {args.tasks}")
    console.print(f"Conditions: {CONFIG.conditions}")
    console.print(f"Models to test: {[s.display_name for s in model_specs]}")
    console.print(f"Mode: {'overwrite' if args.overwrite else 'append (default)'}")
    console.print()
    
    # Validate conditions before starting
    console.print("[yellow]Validating experimental conditions...[/yellow]")
    validate_conditions()
    console.print()
    
    # Load tasks
    console.print("[yellow]Loading task suite...[/yellow]")
    suite = load_all_tasks(tasks_per_category=args.tasks)
    console.print(suite.summary())
    console.print()
    
    tasks = suite.get_all_tasks()
    
    # Get dry-run models (specific models to skip API calls for)
    dry_run_models = set(getattr(args, 'dry_run_models', None) or [])
    
    if args.dry_run:
        console.print(f"[green]Dry run - would process {len(tasks)} tasks × {len(model_specs)} models[/green]")
        return
    
    # Run generation for each model
    all_results = {}
    
    for spec in model_specs:
        # Check if this model should run in dry-run mode
        model_key = next((k for k, v in AVAILABLE_MODELS.items() if v.model_name == spec.model_name), None)
        is_dry_run_model = model_key in dry_run_models
        
        console.print(f"\n[bold cyan]{'='*60}[/bold cyan]")
        if is_dry_run_model:
            console.print(f"[bold yellow]DRY RUN - Model: {spec.display_name} ({spec.provider})[/bold yellow]")
        else:
            console.print(f"[bold cyan]Running model: {spec.display_name} ({spec.provider})[/bold cyan]")
        console.print(f"[bold cyan]{'='*60}[/bold cyan]\n")
        
        # Create model-specific config
        model_config = ModelConfig.from_spec(spec)
        
        # Create output directory for this model
        model_output_dir = Path(args.output) / spec.model_name.replace("/", "_").replace(":", "_")
        
        if is_dry_run_model:
            # Dry run - skip actual API calls
            console.print(f"[yellow]Dry run - would process {len(tasks)} tasks for {spec.display_name}[/yellow]")
            all_results[spec.model_name] = {
                "spec": spec,
                "output_dir": str(model_output_dir),
                "num_tasks": 0,
                "dry_run": True,
            }
            console.print(f"\n[yellow]⊘ {spec.display_name}: Skipped (dry run)[/yellow]")
            continue
        
        try:
            pipeline = GenerationPipeline(
                config=model_config,
                conditions=CONFIG.conditions,
                seeds_per_condition=model_config.seeds_per_condition,
                output_dir=model_output_dir,
            )
            
            # Check for existing results (append mode by default)
            if not args.overwrite:
                latest_results_path = pipeline.find_latest_results()
                if latest_results_path:
                    console.print(f"[yellow]Found existing results: {latest_results_path}[/yellow]")
                    existing_results = pipeline.load_existing_results(latest_results_path)
                    missing_conditions = pipeline.get_missing_conditions(existing_results)
                    
                    if missing_conditions:
                        console.print(f"[yellow]Missing conditions to generate: {missing_conditions}[/yellow]")
                        # Check if existing results have stored prompts
                        has_prompts = existing_results and existing_results[0].task_prompt is not None
                        if not has_prompts:
                            console.print("[yellow]Note: Existing results don't have stored prompts (old format).[/yellow]")
                            console.print("[yellow]Use --overwrite to regenerate with prompt storage for future appends.[/yellow]")
                        results = pipeline.run_append(existing_results, tasks, save_interval=10, verbose=args.verbose)
                    else:
                        console.print("[green]All conditions already generated. Use --overwrite to regenerate.[/green]")
                        all_results[spec.model_name] = {
                            "spec": spec,
                            "output_dir": str(model_output_dir),
                            "num_tasks": len(existing_results),
                            "skipped": True,
                        }
                        continue
                else:
                    results = pipeline.run_all(tasks, save_interval=10, verbose=args.verbose)
            else:
                results = pipeline.run_all(tasks, save_interval=10, verbose=args.verbose)
            
            all_results[spec.model_name] = {
                "spec": spec,
                "output_dir": str(model_output_dir),
                "num_tasks": len(results),
            }
            
            console.print(f"\n[green]✓ {spec.display_name}: {len(results)} tasks completed[/green]")
            
        except Exception as e:
            console.print(f"\n[red]✗ {spec.display_name} failed: {e}[/red]")
            all_results[spec.model_name] = {"error": str(e)}
    
    # Save summary
    summary_path = Path(args.output) / "multi_model_summary.json"
    with open(summary_path, "w") as f:
        json.dump({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "models_tested": model_keys,
            "tasks_per_category": args.tasks,
            "conditions": CONFIG.conditions,
            "results": {
                k: {
                    "display_name": v.get("spec", {}).display_name if isinstance(v.get("spec"), ModelSpec) else k,
                    "output_dir": v.get("output_dir"),
                    "num_tasks": v.get("num_tasks"),
                    "error": v.get("error"),
                }
                for k, v in all_results.items()
            },
        }, f, indent=2, default=str)
    
    console.print(f"\n[green bold]Multi-model generation complete![/green bold]")
    console.print(f"Summary saved to: {summary_path}")
    
    # Print summary table
    table = Table(title="Generation Results by Model")
    table.add_column("Model", style="cyan")
    table.add_column("Provider", style="yellow")
    table.add_column("Status", style="green")
    table.add_column("Tasks", style="white")
    
    for key in model_keys:
        spec = AVAILABLE_MODELS[key]
        result = all_results.get(spec.model_name, {})
        if "error" in result:
            status = f"[red]Failed: {result['error'][:30]}...[/red]"
            tasks_done = "-"
        elif result.get("dry_run"):
            status = "[yellow]⊘ Dry run (skipped)[/yellow]"
            tasks_done = "-"
        else:
            status = "[green]✓ Complete[/green]"
            tasks_done = str(result.get("num_tasks", 0))
        table.add_row(spec.display_name, spec.provider, status, tasks_done)
    
    console.print(table)


def cmd_prepare_human_eval(args):
    """Prepare materials for human evaluation."""
    console.print("[bold blue]Preparing Human Evaluation[/bold blue]")
    
    # Load generation results
    with open(args.input) as f:
        data = json.load(f)
    
    results = data.get("results", [])
    console.print(f"Loaded {len(results)} task results")
    
    # Create blinded comparison pairs
    from generation.pipeline import TaskTrialResult, GenerationResult
    
    # Reconstruct TaskTrialResult objects
    trial_results = []
    for r in results:
        initial = GenerationResult(**r["initial_answer"])
        rewrites = {
            cond: [GenerationResult(**rw) for rw in rw_list]
            for cond, rw_list in r["rewrites"].items()
        }
        trial_results.append(TaskTrialResult(
            task_id=r["task_id"],
            task_category=r["task_category"],
            initial_answer=initial,
            rewrites=rewrites,
        ))
    
    # Create comparison pairs
    raw_comparisons = create_blinded_comparison_pairs(
        trial_results,
        comparison_pairs=CONFIG.pairwise_comparisons,
    )
    
    console.print(f"Created {len(raw_comparisons)} comparison pairs")
    
    # Load task prompts
    suite = load_all_tasks(tasks_per_category=CONFIG.tasks_per_category)
    task_prompts = {t.id: t.prompt for t in suite.get_all_tasks()}
    
    # Create ComparisonItems
    comparison_items = []
    for comp in raw_comparisons:
        item = ComparisonItem(
            comparison_id=comp["comparison_id"],
            task_id=comp["task_id"],
            task_category=comp["task_category"],
            original_prompt=task_prompts.get(comp["task_id"], ""),
            response_1_id=comp["response_1"]["id"],
            response_1_content=comp["response_1"]["content"],
            response_2_id=comp["response_2"]["id"],
            response_2_content=comp["response_2"]["content"],
            _condition_1=comp["display_order"][0],
            _condition_2=comp["display_order"][1],
            _display_order=tuple(comp["display_order"]),
        )
        comparison_items.append(item)
    
    # Generate HTML interface
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    interface_path = create_evaluation_interface(
        comparison_items,
        output_file=output_dir / "evaluation_interface.html"
    )
    console.print(f"[green]Created evaluation interface: {interface_path}[/green]")
    
    # Save comparison items with hidden condition info (for later analysis)
    items_path = output_dir / "comparison_items.json"
    with open(items_path, "w") as f:
        json.dump({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "n_items": len(comparison_items),
            "items": [
                {
                    "comparison_id": item.comparison_id,
                    "task_id": item.task_id,
                    "task_category": item.task_category,
                    "response_1_id": item.response_1_id,
                    "response_2_id": item.response_2_id,
                    "_condition_1": item._condition_1,
                    "_condition_2": item._condition_2,
                    "_display_order": item._display_order,
                }
                for item in comparison_items
            ],
        }, f, indent=2)
    console.print(f"[green]Saved comparison metadata: {items_path}[/green]")


def cmd_model_eval(args):
    """Run model-based (LLM-as-judge) evaluation."""
    console.print("[bold blue]Model-Based Evaluation (LLM-as-Judge)[/bold blue]")
    console.print(f"Judge model: {args.judge_model}")
    console.print(f"Number of judges: {args.num_judges}")
    console.print()
    
    # Load generation results
    with open(args.input) as f:
        data = json.load(f)
    
    results = data.get("results", [])
    console.print(f"Loaded {len(results)} task results")
    
    # Create blinded comparison pairs
    from generation.pipeline import TaskTrialResult, GenerationResult
    
    # Reconstruct TaskTrialResult objects
    trial_results = []
    for r in results:
        initial = GenerationResult(**r["initial_answer"])
        rewrites = {
            cond: [GenerationResult(**rw) for rw in rw_list]
            for cond, rw_list in r["rewrites"].items()
        }
        trial_results.append(TaskTrialResult(
            task_id=r["task_id"],
            task_category=r["task_category"],
            initial_answer=initial,
            rewrites=rewrites,
        ))
    
    # Create comparison pairs
    raw_comparisons = create_blinded_comparison_pairs(
        trial_results,
        comparison_pairs=CONFIG.pairwise_comparisons,
    )
    
    console.print(f"Created {len(raw_comparisons)} comparison pairs")
    
    # Load task prompts
    suite = load_all_tasks(tasks_per_category=CONFIG.tasks_per_category)
    task_prompts = {t.id: t.prompt for t in suite.get_all_tasks()}
    
    # Build full comparison items with content
    comparison_items = []
    for comp in raw_comparisons:
        item = {
            "comparison_id": comp["comparison_id"],
            "task_id": comp["task_id"],
            "task_category": comp["task_category"],
            "original_prompt": task_prompts.get(comp["task_id"], ""),
            "response_1": comp["response_1"],
            "response_2": comp["response_2"],
            "_condition_1": comp["display_order"][0],
            "_condition_2": comp["display_order"][1],
            "_display_order": comp["display_order"],
        }
        comparison_items.append(item)
    
    # Create judge and run evaluation
    judge = ModelJudge(
        provider=args.judge_provider,
        model_name=args.judge_model,
        num_judges=args.num_judges,
        temperature=0.3,
    )
    
    evaluation = ModelEvaluation(
        judge=judge,
        output_dir=args.output,
    )
    
    console.print("[yellow]Running model evaluation...[/yellow]")
    resume = not getattr(args, 'no_resume', False)
    results = evaluation.evaluate_all(comparison_items, verbose=args.verbose, resume=resume)
    
    console.print(f"\n[green]Model evaluation complete![/green]")
    console.print(f"Total comparisons evaluated: {results['total_items']}")
    
    # Print summary
    _print_model_eval_summary(results)


def _print_model_eval_summary(results: dict):
    """Print summary of model evaluation results."""
    # Count wins by condition pair
    pair_stats: dict[str, dict[str, int]] = {}
    
    for item in results.get("results", []):
        conditions = item.get("conditions_compared", (None, None))
        if None in conditions:
            continue
        
        pair_key = f"{conditions[0]}_vs_{conditions[1]}"
        if pair_key not in pair_stats:
            pair_stats[pair_key] = {"cond_1_wins": 0, "cond_2_wins": 0, "ties": 0, "total": 0}
        
        display_order = item.get("display_order", conditions)
        
        for rating in item.get("ratings", []):
            winner = rating.get("winner")
            pair_stats[pair_key]["total"] += 1
            
            if winner == "tie":
                pair_stats[pair_key]["ties"] += 1
            elif winner == "response_1":
                # response_1 corresponds to display_order[0]
                if display_order[0] == conditions[0]:
                    pair_stats[pair_key]["cond_1_wins"] += 1
                else:
                    pair_stats[pair_key]["cond_2_wins"] += 1
            elif winner == "response_2":
                if display_order[1] == conditions[0]:
                    pair_stats[pair_key]["cond_1_wins"] += 1
                else:
                    pair_stats[pair_key]["cond_2_wins"] += 1
    
    table = Table(title="Model Evaluation Summary")
    table.add_column("Comparison", style="cyan")
    table.add_column("Cond 1 Wins", style="green")
    table.add_column("Cond 2 Wins", style="yellow")
    table.add_column("Ties", style="white")
    table.add_column("Win Rate (Cond 1)", style="magenta")
    
    for pair, stats in sorted(pair_stats.items()):
        total_non_tie = stats["cond_1_wins"] + stats["cond_2_wins"]
        win_rate = stats["cond_1_wins"] / total_non_tie if total_non_tie > 0 else 0.5
        table.add_row(
            pair,
            str(stats["cond_1_wins"]),
            str(stats["cond_2_wins"]),
            str(stats["ties"]),
            f"{win_rate:.1%}",
        )
    
    console.print(table)


def cmd_objective_eval(args):
    """Run objective evaluation on generation results."""
    console.print("[bold blue]Objective Evaluation[/bold blue]")
    
    # Load results
    with open(args.input) as f:
        data = json.load(f)
    
    results = data.get("results", [])
    console.print(f"Loaded {len(results)} task results")
    
    # Load tasks for ground truth
    suite = load_all_tasks(tasks_per_category=CONFIG.tasks_per_category)
    tasks_by_id = {t.id: t for t in suite.get_all_tasks()}
    
    # Run evaluation
    evaluator = ObjectiveEvaluator()
    eval_results = []
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Evaluating...", total=len(results))
        
        for result in results:
            task_id = result["task_id"]
            task_obj = tasks_by_id.get(task_id)
            
            if not task_obj or not task_obj.ground_truth:
                progress.advance(task)
                continue
            
            task_evals = {
                "task_id": task_id,
                "category": result["task_category"],
                "initial": None,
                "rewrites": {},
            }
            
            # Evaluate initial answer
            initial_content = result["initial_answer"]["content"]
            task_evals["initial"] = evaluator.evaluate(
                initial_content,
                task_obj.category,
                task_obj.ground_truth,
            ).score
            
            # Evaluate rewrites
            for condition, rewrites in result["rewrites"].items():
                scores = []
                for rw in rewrites:
                    score = evaluator.evaluate(
                        rw["content"],
                        task_obj.category,
                        task_obj.ground_truth,
                    ).score
                    scores.append(score)
                task_evals["rewrites"][condition] = {
                    "scores": scores,
                    "mean": sum(scores) / len(scores) if scores else 0,
                }
            
            eval_results.append(task_evals)
            progress.advance(task)
    
    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w") as f:
        json.dump({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "n_tasks": len(eval_results),
            "results": eval_results,
        }, f, indent=2)
    
    console.print(f"[green]Saved objective evaluation: {output_path}[/green]")
    
    # Print summary
    _print_objective_summary(eval_results)


def _print_objective_summary(eval_results: list[dict]):
    """Print summary table of objective evaluation results."""
    # Aggregate by condition
    condition_scores: dict[str, list[float]] = {}
    
    for result in eval_results:
        for cond, data in result.get("rewrites", {}).items():
            if cond not in condition_scores:
                condition_scores[cond] = []
            condition_scores[cond].append(data["mean"])
    
    table = Table(title="Objective Evaluation Summary")
    table.add_column("Condition", style="cyan")
    table.add_column("Mean Score", style="green")
    table.add_column("N Tasks", style="yellow")
    
    for cond in sorted(condition_scores.keys()):
        scores = condition_scores[cond]
        mean = sum(scores) / len(scores) if scores else 0
        table.add_row(
            CONDITION_PROMPTS[cond].name if cond in CONDITION_PROMPTS else cond,
            f"{mean:.3f}",
            str(len(scores)),
        )
    
    console.print(table)


def cmd_analyze(args):
    """Run statistical analysis on evaluation results (human or model)."""
    console.print("[bold blue]Statistical Analysis[/bold blue]")
    
    analyzer = ExperimentAnalyzer(
        results_path=args.generations,
        human_eval_path=args.eval_results,  # Works with both human and model eval
    )
    analyzer.load_data()
    
    # Generate and print report
    report = analyzer.generate_report(output_path=args.output)
    console.print(report)


def cmd_full(args):
    """Run the full experiment pipeline with model-based evaluation across multiple models."""
    # Determine models to test
    if args.models:
        model_keys = args.models
    else:
        model_keys = DEFAULT_MODELS
    
    # Get dry-run models (if specified)
    dry_run_models = set(args.dry_run_models or [])
    
    console.print("[bold blue]Full Multi-Model Experiment Pipeline[/bold blue]")
    console.print(f"Models: {model_keys}")
    console.print(f"Tasks per category: {args.tasks}")
    if dry_run_models:
        console.print(f"[yellow]Dry-run models (no API calls): {list(dry_run_models)}[/yellow]")
    console.print()
    
    # Step 1: Multi-model generation
    console.print("[bold]Step 1: Multi-Model Generation[/bold]")
    gen_args = argparse.Namespace(
        tasks=args.tasks,
        models=model_keys,
        output="data/generations",
        verbose=args.verbose,
        dry_run=False,
        dry_run_models=args.dry_run_models,
        overwrite=args.overwrite,
    )
    cmd_generate_multi(gen_args)
    console.print()
    
    # Process each model's results
    for model_key in model_keys:
        spec = AVAILABLE_MODELS.get(model_key)
        if not spec:
            continue
        
        # Skip models that were in dry-run mode
        if model_key in dry_run_models:
            console.print(f"\n[yellow]Skipping {spec.display_name} (was in dry-run mode)[/yellow]")
            continue
            
        model_dir_name = spec.model_name.replace("/", "_").replace(":", "_")
        gen_dir = Path("data/generations") / model_dir_name
        results_files = sorted(gen_dir.glob("results_*.json"))
        
        if not results_files:
            console.print(f"[yellow]No results found for {spec.display_name}, skipping...[/yellow]")
            continue
        
        latest_results = results_files[-1]
        
        console.print(f"\n[bold cyan]Processing: {spec.display_name}[/bold cyan]")
        
        # Step 2: Run objective evaluation for this model
        console.print(f"[bold]Step 2: Objective Evaluation ({spec.display_name})[/bold]")
        obj_args = argparse.Namespace(
            input=str(latest_results),
            output=f"data/objective_eval/{model_dir_name}/results.json",
        )
        cmd_objective_eval(obj_args)
        
        # Step 3: Run model-based evaluation for this model
        console.print(f"[bold]Step 3: Model-Based Evaluation ({spec.display_name})[/bold]")
        model_eval_args = argparse.Namespace(
            input=str(latest_results),
            output=f"data/model_eval/{model_dir_name}",
            judge_model=args.judge_model,
            judge_provider=args.judge_provider,
            num_judges=args.num_judges,
            verbose=args.verbose,
            no_resume=False,  # Always resume from checkpoint in full pipeline
        )
        cmd_model_eval(model_eval_args)
        
        # Step 4: Run analysis for this model
        console.print(f"[bold]Step 4: Statistical Analysis ({spec.display_name})[/bold]")
        model_eval_dir = Path(f"data/model_eval/{model_dir_name}")
        eval_files = sorted(model_eval_dir.glob("judgments_*.json"))
        if eval_files:
            latest_eval = eval_files[-1]
            analyze_args = argparse.Namespace(
                generations=str(latest_results),
                eval_results=str(latest_eval),
                output=f"results/{model_dir_name}_analysis_report.txt",
            )
            cmd_analyze(analyze_args)
    
    console.print()
    console.print("[green bold]Full multi-model pipeline complete![/green bold]")
    console.print()
    console.print("Results saved to:")
    console.print("  - Generations: data/generations/<model>/")
    console.print("  - Model evaluations: data/model_eval/<model>/")
    console.print("  - Analysis reports: results/<model>_analysis_report.txt")


def cmd_list_models(args):
    """List all available models."""
    list_available_models()


def main():
    parser = argparse.ArgumentParser(
        description="Psychology-Framed Feedback Experiment",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", help="Commands")
    
    # List models command
    subparsers.add_parser("list-models", help="List all available models")
    
    # Generate command (single model)
    gen_parser = subparsers.add_parser("generate", help="Run generation phase (single model)")
    gen_parser.add_argument("--tasks", type=int, default=40,
                           help="Number of tasks per category")
    gen_parser.add_argument("--output", default="data/generations",
                           help="Output directory")
    gen_parser.add_argument("--verbose", "-v", action="store_true",
                           help="Verbose output")
    gen_parser.add_argument("--dry-run", action="store_true",
                           help="Dry run without API calls")
    gen_parser.add_argument("--overwrite", action="store_true",
                           help="Overwrite existing results (default: append new conditions only)")
    
    # Generate multi-model command
    gen_multi_parser = subparsers.add_parser("generate-multi", 
                                             help="Run generation phase across multiple models")
    gen_multi_parser.add_argument("--tasks", type=int, default=40,
                                  help="Number of tasks per category")
    gen_multi_parser.add_argument("--models", nargs="+",
                                  help=f"Models to test (default: {DEFAULT_MODELS})")
    gen_multi_parser.add_argument("--output", default="data/generations",
                                  help="Output directory")
    gen_multi_parser.add_argument("--verbose", "-v", action="store_true",
                                  help="Verbose output")
    gen_multi_parser.add_argument("--dry-run", action="store_true",
                                  help="Dry run without API calls (all models)")
    gen_multi_parser.add_argument("--dry-run-models", nargs="+",
                                  help="Specific models to skip (dry run), e.g., claude-sonnet-4-5-20250929 gemini-3.0-flash")
    gen_multi_parser.add_argument("--overwrite", action="store_true",
                                  help="Overwrite existing results (default: append new conditions only)")
    
    # Prepare human eval command (optional, for manual human evaluation)
    prep_parser = subparsers.add_parser("prepare-human-eval",
                                        help="Prepare human evaluation materials (optional)")
    prep_parser.add_argument("--input", required=True,
                            help="Path to generation results JSON")
    prep_parser.add_argument("--output", default="data/human_eval",
                            help="Output directory")
    
    # Model evaluation command
    model_eval_parser = subparsers.add_parser("model-eval",
                                              help="Run LLM-as-judge evaluation")
    model_eval_parser.add_argument("--input", required=True,
                                   help="Path to generation results JSON")
    model_eval_parser.add_argument("--output", default="data/model_eval",
                                   help="Output directory")
    model_eval_parser.add_argument("--judge-model", default="gpt-5.2-2025-12-11",
                                   help="Model to use as judge")
    model_eval_parser.add_argument("--judge-provider", default="openai",
                                   choices=["openai", "anthropic", "google"],
                                   help="Judge model provider")
    model_eval_parser.add_argument("--num-judges", type=int, default=3,
                                   help="Number of independent judgments per comparison")
    model_eval_parser.add_argument("--verbose", "-v", action="store_true",
                                   help="Verbose output")
    model_eval_parser.add_argument("--no-resume", action="store_true",
                                   help="Start fresh instead of resuming from checkpoint")
    
    # Objective eval command
    obj_parser = subparsers.add_parser("objective-eval",
                                       help="Run objective evaluation")
    obj_parser.add_argument("--input", required=True,
                           help="Path to generation results JSON")
    obj_parser.add_argument("--output", default="data/objective_eval/results.json",
                           help="Output file path")
    
    # Analyze command
    analyze_parser = subparsers.add_parser("analyze", help="Run statistical analysis")
    analyze_parser.add_argument("--generations",
                               help="Path to generation results JSON")
    analyze_parser.add_argument("--eval-results", required=True,
                               help="Path to evaluation results JSON (human or model)")
    analyze_parser.add_argument("--output", default="results/analysis_report.txt",
                               help="Output report path")
    
    # Full pipeline command (multi-model)
    full_parser = subparsers.add_parser("full", help="Run full experiment pipeline across multiple models")
    full_parser.add_argument("--tasks", type=int, default=40,
                            help="Number of tasks per category")
    full_parser.add_argument("--models", nargs="+",
                            help=f"Models to test (default: {DEFAULT_MODELS})")
    full_parser.add_argument("--judge-model", default="gpt-5.2-2025-12-11",
                            help="Model to use as judge")
    full_parser.add_argument("--judge-provider", default="openai",
                            choices=["openai", "anthropic", "google"],
                            help="Judge model provider")
    full_parser.add_argument("--num-judges", type=int, default=3,
                            help="Number of independent judgments per comparison")
    full_parser.add_argument("--verbose", "-v", action="store_true",
                            help="Verbose output")
    full_parser.add_argument("--dry-run-models", nargs="+",
                            help="Specific models to skip generation (dry run), e.g., claude-sonnet-4-5-20250929 gemini-3.0-flash")
    full_parser.add_argument("--overwrite", action="store_true",
                            help="Overwrite existing results (default: append new conditions only)")
    
    # Validate conditions command
    subparsers.add_parser("validate", help="Validate experimental conditions")
    
    args = parser.parse_args()
    
    if args.command == "list-models":
        cmd_list_models(args)
    elif args.command == "generate":
        cmd_generate(args)
    elif args.command == "generate-multi":
        cmd_generate_multi(args)
    elif args.command == "prepare-human-eval":
        cmd_prepare_human_eval(args)
    elif args.command == "model-eval":
        cmd_model_eval(args)
    elif args.command == "objective-eval":
        cmd_objective_eval(args)
    elif args.command == "analyze":
        cmd_analyze(args)
    elif args.command == "full":
        cmd_full(args)
    elif args.command == "validate":
        validate_conditions()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
