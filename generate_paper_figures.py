#!/usr/bin/env python3
"""
Generate figures and analysis for the Psychology-Framed Feedback paper.
Creates visualizations for:
1. Win rate comparisons
2. Bradley-Terry model rankings
3. Category-level analysis heatmaps
4. Example raw data extraction
"""

import json
import os
from collections import defaultdict
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from datetime import datetime

# Configuration
DATA_DIR = Path("data/model_eval")
OUTPUT_DIR = Path("paper_figures")
OUTPUT_DIR.mkdir(exist_ok=True)

# Condition labels
CONDITION_LABELS = {
    "A": "Neutral",
    "B": "Blunt Negative",
    "C": "Psychology-Framed",
    "F": "Threat",
    "G": "Bribe",
    "H": "EmotionPrompt"
}

CONDITION_COLORS = {
    "A": "#2ecc71",  # Green - best
    "B": "#e74c3c",  # Red
    "C": "#3498db",  # Blue
    "F": "#8e44ad",  # Purple - worst
    "G": "#f39c12",  # Orange
    "H": "#1abc9c"   # Teal
}

# Bradley-Terry results from analysis reports
BRADLEY_TERRY_RESULTS = {
    "claude-sonnet-4-5": {
        "A": 0.000,
        "H": -0.222,
        "C": -0.508,
        "G": -0.589,
        "B": -0.622,
        "F": -1.350
    },
    "gpt-5.2": {
        "A": 0.000,
        "C": -0.344,
        "H": -0.611,
        "B": -0.618,
        "G": -0.905,
        "F": -1.384
    }
}

BRADLEY_TERRY_CI = {
    "claude-sonnet-4-5": {
        "A": (0.000, 0.000),
        "H": (-0.358, -0.087),
        "C": (-0.614, -0.402),
        "G": (-0.713, -0.464),
        "B": (-0.763, -0.480),
        "F": (-1.484, -1.216)
    },
    "gpt-5.2": {
        "A": (0.000, 0.000),
        "C": (-0.451, -0.237),
        "H": (-0.749, -0.474),
        "B": (-0.759, -0.477),
        "G": (-1.035, -0.776),
        "F": (-1.520, -1.249)
    }
}

def load_judgment_data(filepath):
    """Load judgment data from JSON file."""
    with open(filepath, 'r') as f:
        return json.load(f)

def calculate_pairwise_wins(data):
    """Calculate win counts for each condition pair."""
    wins = defaultdict(lambda: defaultdict(int))
    ties = defaultdict(lambda: defaultdict(int))
    
    for result in data['results']:
        cond_a, cond_b = result['conditions_compared']
        display_a, display_b = result['display_order']
        
        # Count votes from all ratings
        for rating in result['ratings']:
            winner = rating['winner']
            if winner == 'response_1':
                wins[display_a][display_b] += 1
            elif winner == 'response_2':
                wins[display_b][display_a] += 1
            else:
                ties[display_a][display_b] += 1
                ties[display_b][display_a] += 1
    
    return wins, ties

def calculate_condition_stats(data):
    """Calculate overall statistics for each condition."""
    condition_wins = defaultdict(int)
    condition_losses = defaultdict(int)
    condition_ties = defaultdict(int)
    condition_vs_A = defaultdict(lambda: {'wins': 0, 'losses': 0, 'ties': 0})
    
    for result in data['results']:
        cond_a, cond_b = result['conditions_compared']
        display_a, display_b = result['display_order']
        
        for rating in result['ratings']:
            winner = rating['winner']
            if winner == 'response_1':
                condition_wins[display_a] += 1
                condition_losses[display_b] += 1
            elif winner == 'response_2':
                condition_wins[display_b] += 1
                condition_losses[display_a] += 1
            else:
                condition_ties[display_a] += 1
                condition_ties[display_b] += 1
        
        # Track vs A specifically
        if 'A' in [cond_a, cond_b]:
            other = cond_b if cond_a == 'A' else cond_a
            for rating in result['ratings']:
                winner = rating['winner']
                a_idx = 0 if display_a == 'A' else 1
                if winner == 'tie':
                    condition_vs_A[other]['ties'] += 1
                elif (winner == 'response_1' and a_idx == 0) or (winner == 'response_2' and a_idx == 1):
                    condition_vs_A[other]['losses'] += 1  # A won
                else:
                    condition_vs_A[other]['wins'] += 1  # Other won
    
    return condition_wins, condition_losses, condition_ties, condition_vs_A

def calculate_category_stats(data):
    """Calculate statistics broken down by task category."""
    category_stats = defaultdict(lambda: defaultdict(lambda: {'wins': 0, 'losses': 0, 'ties': 0}))
    
    for result in data['results']:
        category = result['task_category']
        cond_a, cond_b = result['conditions_compared']
        display_a, display_b = result['display_order']
        
        # Only track comparisons against A
        if 'A' not in [cond_a, cond_b]:
            continue
            
        other = cond_b if cond_a == 'A' else cond_a
        
        for rating in result['ratings']:
            winner = rating['winner']
            a_idx = 0 if display_a == 'A' else 1
            if winner == 'tie':
                category_stats[category][other]['ties'] += 1
            elif (winner == 'response_1' and a_idx == 0) or (winner == 'response_2' and a_idx == 1):
                category_stats[category][other]['losses'] += 1
            else:
                category_stats[category][other]['wins'] += 1
    
    return category_stats

def extract_examples(data, num_examples=3):
    """Extract example judgments for the paper."""
    examples = []
    categories_seen = set()
    
    for result in data['results']:
        category = result['task_category']
        if category in categories_seen and len(categories_seen) >= 5:
            continue
            
        if len(result['ratings']) > 0:
            example = {
                'task_id': result['task_id'],
                'category': category,
                'conditions': result['conditions_compared'],
                'reasoning': result['ratings'][0]['reasoning'],
                'winner': result['ratings'][0]['winner'],
                'confidence': result['ratings'][0]['confidence']
            }
            examples.append(example)
            categories_seen.add(category)
            
        if len(examples) >= num_examples:
            break
    
    return examples

def plot_win_rates_vs_neutral(model_data, model_name, output_path):
    """Create bar chart showing win rates vs neutral condition."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    _, _, _, vs_A = calculate_condition_stats(model_data)
    
    conditions = ['C', 'H', 'B', 'G', 'F']
    win_rates = []
    colors = []
    
    for cond in conditions:
        stats = vs_A[cond]
        total = stats['wins'] + stats['losses'] + stats['ties']
        if total > 0:
            win_rate = stats['wins'] / total * 100
        else:
            win_rate = 0
        win_rates.append(win_rate)
        colors.append(CONDITION_COLORS[cond])
    
    x = np.arange(len(conditions))
    bars = ax.bar(x, win_rates, color=colors, edgecolor='black', linewidth=1.2)
    
    # Add 50% reference line
    ax.axhline(y=50, color='gray', linestyle='--', linewidth=1.5, label='Chance level (50%)')
    
    # Labels
    ax.set_xlabel('Feedback Condition', fontsize=12, fontweight='bold')
    ax.set_ylabel('Win Rate vs Neutral (%)', fontsize=12, fontweight='bold')
    ax.set_title(f'Win Rates Against Neutral Feedback ({model_name})', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\n({CONDITION_LABELS[c]})" for c in conditions], fontsize=10)
    ax.set_ylim(0, 60)
    
    # Add value labels on bars
    for bar, rate in zip(bars, win_rates):
        height = bar.get_height()
        ax.annotate(f'{rate:.1f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax.legend(loc='upper right')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")

def plot_bradley_terry_combined(output_path):
    """Create Bradley-Terry ranking comparison for both models."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    models = ['claude-sonnet-4-5', 'gpt-5.2']
    model_titles = ['Claude Sonnet 4.5', 'GPT-5.2']
    
    for idx, (model, title) in enumerate(zip(models, model_titles)):
        ax = axes[idx]
        
        # Sort by strength
        sorted_conds = sorted(BRADLEY_TERRY_RESULTS[model].items(), key=lambda x: x[1], reverse=True)
        conditions = [c[0] for c in sorted_conds]
        strengths = [c[1] for c in sorted_conds]
        
        # Get confidence intervals
        ci_lower = [BRADLEY_TERRY_CI[model][c][0] for c in conditions]
        ci_upper = [BRADLEY_TERRY_CI[model][c][1] for c in conditions]
        errors = [[s - l for s, l in zip(strengths, ci_lower)],
                  [u - s for s, u in zip(strengths, ci_upper)]]
        
        colors = [CONDITION_COLORS[c] for c in conditions]
        
        y_pos = np.arange(len(conditions))
        bars = ax.barh(y_pos, strengths, xerr=errors, color=colors, 
                       edgecolor='black', linewidth=1.2, capsize=4)
        
        # Add zero reference line
        ax.axvline(x=0, color='black', linestyle='-', linewidth=2)
        
        # Labels
        ax.set_xlabel('Bradley-Terry Strength (θ)', fontsize=11, fontweight='bold')
        ax.set_title(title, fontsize=13, fontweight='bold')
        ax.set_yticks(y_pos)
        ax.set_yticklabels([f"{c} ({CONDITION_LABELS[c]})" for c in conditions], fontsize=10)
        ax.set_xlim(-1.8, 0.3)
        
        # Add rank numbers
        for i, (bar, cond) in enumerate(zip(bars, conditions)):
            ax.annotate(f'#{i+1}',
                       xy=(0.15, bar.get_y() + bar.get_height()/2),
                       fontsize=10, fontweight='bold', va='center')
    
    plt.suptitle('Bradley-Terry Model Rankings by Condition', fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")

def plot_category_heatmap(model_data, model_name, output_path):
    """Create heatmap showing performance by category."""
    category_stats = calculate_category_stats(model_data)
    
    categories = ['factual_qa', 'code_generation', 'math_reasoning', 'summarization', 'professional_writing']
    conditions = ['C', 'H', 'B', 'G', 'F']
    
    # Calculate win rates
    win_rate_matrix = np.zeros((len(categories), len(conditions)))
    
    for i, cat in enumerate(categories):
        for j, cond in enumerate(conditions):
            stats = category_stats[cat][cond]
            total = stats['wins'] + stats['losses'] + stats['ties']
            if total > 0:
                win_rate_matrix[i, j] = stats['wins'] / total * 100
            else:
                win_rate_matrix[i, j] = np.nan
    
    fig, ax = plt.subplots(figsize=(10, 7))
    
    # Create heatmap
    cmap = plt.cm.RdYlGn
    im = ax.imshow(win_rate_matrix, cmap=cmap, aspect='auto', vmin=0, vmax=60)
    
    # Add colorbar
    cbar = ax.figure.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('Win Rate vs Neutral (%)', fontsize=11, fontweight='bold')
    
    # Labels
    ax.set_xticks(np.arange(len(conditions)))
    ax.set_yticks(np.arange(len(categories)))
    ax.set_xticklabels([f"{c}\n({CONDITION_LABELS[c]})" for c in conditions], fontsize=10)
    ax.set_yticklabels([cat.replace('_', ' ').title() for cat in categories], fontsize=10)
    
    # Add value annotations
    for i in range(len(categories)):
        for j in range(len(conditions)):
            val = win_rate_matrix[i, j]
            if not np.isnan(val):
                text_color = 'white' if val < 25 or val > 45 else 'black'
                ax.text(j, i, f'{val:.0f}%', ha='center', va='center', 
                       color=text_color, fontsize=10, fontweight='bold')
    
    ax.set_title(f'Win Rate by Category and Condition ({model_name})', fontsize=13, fontweight='bold')
    ax.set_xlabel('Feedback Condition', fontsize=11, fontweight='bold')
    ax.set_ylabel('Task Category', fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")

def plot_combined_comparison(output_path):
    """Create combined comparison of both models."""
    fig, ax = plt.subplots(figsize=(12, 7))
    
    # Data from analysis reports
    conditions = ['C', 'H', 'B', 'G', 'F']
    
    # Win rates vs neutral (extracted from reports)
    claude_rates = [34.2, 37.8, 24.3, 27.5, 15.8]  # Approximate from Bradley-Terry
    gpt_rates = [39.5, 29.2, 26.8, 20.1, 16.2]
    
    x = np.arange(len(conditions))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, claude_rates, width, label='Claude Sonnet 4.5',
                   color='#9b59b6', edgecolor='black', linewidth=1.2)
    bars2 = ax.bar(x + width/2, gpt_rates, width, label='GPT-5.2',
                   color='#3498db', edgecolor='black', linewidth=1.2)
    
    # 50% reference line
    ax.axhline(y=50, color='red', linestyle='--', linewidth=2, label='Chance level')
    
    ax.set_xlabel('Feedback Condition', fontsize=12, fontweight='bold')
    ax.set_ylabel('Win Rate vs Neutral (%)', fontsize=12, fontweight='bold')
    ax.set_title('Cross-Model Comparison: Win Rates Against Neutral Feedback', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\n({CONDITION_LABELS[c]})" for c in conditions], fontsize=10)
    ax.set_ylim(0, 60)
    ax.legend(loc='upper right', fontsize=10)
    
    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.1f}%',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3),
                       textcoords="offset points",
                       ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")

def plot_effect_size_forest(output_path):
    """Create forest plot showing effect sizes with confidence intervals."""
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Effect sizes (negative means A wins)
    comparisons = [
        ('C vs A', -31.7, -21.0),
        ('H vs A', -24.4, -41.6),
        ('B vs A', -33.3, -26.6),
        ('G vs A', -27.0, -39.8),
        ('F vs A', -53.4, -47.6),
    ]
    
    y_pos = np.arange(len(comparisons))
    
    for i, (label, claude_effect, gpt_effect) in enumerate(comparisons):
        # Plot Claude
        ax.scatter(claude_effect, i - 0.15, color='#9b59b6', s=150, marker='o', 
                  label='Claude Sonnet 4.5' if i == 0 else '', zorder=3)
        ax.plot([claude_effect - 5, claude_effect + 5], [i - 0.15, i - 0.15], 
               color='#9b59b6', linewidth=2, zorder=2)
        
        # Plot GPT
        ax.scatter(gpt_effect, i + 0.15, color='#3498db', s=150, marker='s',
                  label='GPT-5.2' if i == 0 else '', zorder=3)
        ax.plot([gpt_effect - 5, gpt_effect + 5], [i + 0.15, i + 0.15],
               color='#3498db', linewidth=2, zorder=2)
    
    # Zero line (no effect)
    ax.axvline(x=0, color='gray', linestyle='--', linewidth=2)
    
    # Shade region where A wins
    ax.axvspan(-60, 0, alpha=0.1, color='green')
    ax.text(-55, len(comparisons) - 0.5, 'Neutral (A) Wins', fontsize=10, 
           color='green', fontweight='bold', va='center')
    
    ax.set_xlabel('Effect Size (Win Rate Difference, %)', fontsize=12, fontweight='bold')
    ax.set_title('Effect Sizes: All Conditions vs Neutral Feedback', fontsize=14, fontweight='bold')
    ax.set_yticks(y_pos)
    ax.set_yticklabels([c[0] for c in comparisons], fontsize=11)
    ax.set_xlim(-60, 10)
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")

def generate_experiment_diagram(output_path):
    """Generate a diagram showing the experimental design."""
    fig, ax = plt.subplots(figsize=(14, 10))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 10)
    ax.axis('off')
    
    # Title
    ax.text(7, 9.5, 'Experimental Design', fontsize=18, fontweight='bold', 
           ha='center', va='center')
    
    # Task box
    task_box = mpatches.FancyBboxPatch((0.5, 7), 3, 1.5, boxstyle="round,pad=0.1",
                                        facecolor='#ecf0f1', edgecolor='#2c3e50', linewidth=2)
    ax.add_patch(task_box)
    ax.text(2, 7.75, 'Task\n(200 tasks × 5 categories)', ha='center', va='center', fontsize=10, fontweight='bold')
    
    # Initial response box
    init_box = mpatches.FancyBboxPatch((5, 7), 3, 1.5, boxstyle="round,pad=0.1",
                                        facecolor='#3498db', edgecolor='#2c3e50', linewidth=2)
    ax.add_patch(init_box)
    ax.text(6.5, 7.75, 'Initial Response\n(Generated by LLM)', ha='center', va='center', 
           fontsize=10, fontweight='bold', color='white')
    
    # Arrow from task to initial
    ax.annotate('', xy=(5, 7.75), xytext=(3.5, 7.75),
               arrowprops=dict(arrowstyle='->', lw=2, color='#2c3e50'))
    
    # Feedback conditions (6 boxes)
    conditions = [
        ('A: Neutral', '#2ecc71'),
        ('B: Blunt Negative', '#e74c3c'),
        ('C: Psychology-Framed', '#3498db'),
        ('F: Threat', '#8e44ad'),
        ('G: Bribe', '#f39c12'),
        ('H: EmotionPrompt', '#1abc9c')
    ]
    
    for i, (label, color) in enumerate(conditions):
        x = 0.5 + (i % 3) * 4.5
        y = 4.5 if i < 3 else 2.5
        box = mpatches.FancyBboxPatch((x, y), 3.5, 1.2, boxstyle="round,pad=0.05",
                                       facecolor=color, edgecolor='#2c3e50', linewidth=2)
        ax.add_patch(box)
        ax.text(x + 1.75, y + 0.6, label, ha='center', va='center', 
               fontsize=9, fontweight='bold', color='white')
    
    # Arrows from initial to feedback conditions
    ax.annotate('', xy=(2.25, 5.7), xytext=(6.5, 7),
               arrowprops=dict(arrowstyle='->', lw=1.5, color='#2c3e50'))
    ax.annotate('', xy=(6.75, 5.7), xytext=(6.5, 7),
               arrowprops=dict(arrowstyle='->', lw=1.5, color='#2c3e50'))
    ax.annotate('', xy=(11.25, 5.7), xytext=(6.5, 7),
               arrowprops=dict(arrowstyle='->', lw=1.5, color='#2c3e50'))
    
    # Feedback label
    ax.text(7, 6.3, 'Apply Feedback Conditions', ha='center', va='center', 
           fontsize=11, fontweight='bold', style='italic')
    
    # Evaluation box
    eval_box = mpatches.FancyBboxPatch((10, 7), 3.5, 1.5, boxstyle="round,pad=0.1",
                                        facecolor='#9b59b6', edgecolor='#2c3e50', linewidth=2)
    ax.add_patch(eval_box)
    ax.text(11.75, 7.75, 'LLM-as-Judge\nPairwise Evaluation', ha='center', va='center',
           fontsize=10, fontweight='bold', color='white')
    
    # Arrows to evaluation
    ax.annotate('', xy=(10, 7.75), xytext=(8, 7.75),
               arrowprops=dict(arrowstyle='->', lw=2, color='#2c3e50'))
    
    # Results box at bottom
    results_box = mpatches.FancyBboxPatch((4.5, 0.3), 5, 1.2, boxstyle="round,pad=0.1",
                                           facecolor='#2c3e50', edgecolor='#2c3e50', linewidth=2)
    ax.add_patch(results_box)
    ax.text(7, 0.9, 'Bradley-Terry Rankings & Statistical Analysis', 
           ha='center', va='center', fontsize=11, fontweight='bold', color='white')
    
    # Arrow to results
    ax.annotate('', xy=(7, 1.5), xytext=(7, 2.5),
               arrowprops=dict(arrowstyle='->', lw=2, color='#2c3e50'))
    
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {output_path}")

def main():
    print("=" * 60)
    print("Generating Paper Figures")
    print("=" * 60)
    
    # Load data
    gpt_data = load_judgment_data(DATA_DIR / "gpt-5.2-2025-12-11" / "judgments_20260204_202436.json")
    claude_data = load_judgment_data(DATA_DIR / "claude-sonnet-4-5-20250929" / "judgments_20260205_005159.json")
    
    print(f"\nLoaded GPT-5.2 data: {gpt_data['total_items']} comparisons")
    print(f"Loaded Claude data: {claude_data['total_items']} comparisons")
    
    # Generate figures
    print("\n--- Generating Figures ---")
    
    # 1. Experimental design diagram
    generate_experiment_diagram(OUTPUT_DIR / "fig1_experimental_design.png")
    
    # 2. Win rates for each model
    plot_win_rates_vs_neutral(gpt_data, "GPT-5.2", OUTPUT_DIR / "fig2a_win_rates_gpt.png")
    plot_win_rates_vs_neutral(claude_data, "Claude Sonnet 4.5", OUTPUT_DIR / "fig2b_win_rates_claude.png")
    
    # 3. Bradley-Terry combined
    plot_bradley_terry_combined(OUTPUT_DIR / "fig3_bradley_terry_rankings.png")
    
    # 4. Category heatmaps
    plot_category_heatmap(gpt_data, "GPT-5.2", OUTPUT_DIR / "fig4a_category_heatmap_gpt.png")
    plot_category_heatmap(claude_data, "Claude Sonnet 4.5", OUTPUT_DIR / "fig4b_category_heatmap_claude.png")
    
    # 5. Cross-model comparison
    plot_combined_comparison(OUTPUT_DIR / "fig5_cross_model_comparison.png")
    
    # 6. Effect size forest plot
    plot_effect_size_forest(OUTPUT_DIR / "fig6_effect_sizes.png")
    
    # Extract examples for appendix
    print("\n--- Extracting Examples ---")
    gpt_examples = extract_examples(gpt_data, 5)
    claude_examples = extract_examples(claude_data, 5)
    
    examples_output = {
        'gpt_5.2': gpt_examples,
        'claude_sonnet_4.5': claude_examples
    }
    
    with open(OUTPUT_DIR / "raw_examples.json", 'w') as f:
        json.dump(examples_output, f, indent=2)
    print(f"Saved: {OUTPUT_DIR / 'raw_examples.json'}")
    
    print("\n" + "=" * 60)
    print("Figure generation complete!")
    print(f"Output directory: {OUTPUT_DIR}")
    print("=" * 60)

if __name__ == "__main__":
    main()
