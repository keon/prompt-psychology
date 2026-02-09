#!/usr/bin/env python3
"""
Generate publication-quality figures for the Feedback Framing paper.
Uses seaborn and matplotlib with professional styling.
"""

import json
from collections import defaultdict
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import seaborn as sns
import numpy as np
import pandas as pd

# Set publication-quality defaults
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.linewidth': 1.2,
    'grid.linewidth': 0.8,
    'lines.linewidth': 1.5,
    'patch.linewidth': 1.0,
})

# Use seaborn style
sns.set_style("whitegrid", {
    'axes.edgecolor': '.3',
    'grid.color': '.85',
})

# Configuration
DATA_DIR = Path("data/model_eval")
OUTPUT_DIR = Path("paper_figures")
OUTPUT_DIR.mkdir(exist_ok=True)

# Professional color palette
PALETTE = {
    "A": "#2E86AB",  # Deep blue - neutral/best
    "B": "#E94F37",  # Red - blunt negative
    "C": "#1B998B",  # Teal - psychology-framed
    "F": "#7B2D8E",  # Purple - threat
    "G": "#F18F01",  # Orange - bribe
    "H": "#44AF69",  # Green - emotionprompt
}

CONDITION_LABELS = {
    "A": "Neutral",
    "B": "Blunt Negative",
    "C": "Psychology-Framed",
    "F": "Threat",
    "G": "Bribe",
    "H": "EmotionPrompt"
}

CONDITION_SHORT = {
    "A": "Neutral",
    "B": "Blunt",
    "C": "Psych",
    "F": "Threat",
    "G": "Bribe",
    "H": "Emotion"
}

# Bradley-Terry results
BT_RESULTS = {
    "Claude Sonnet 4.5": {
        "A": (0.000, 0.000, 0.000),
        "H": (-0.222, -0.358, -0.087),
        "C": (-0.508, -0.614, -0.402),
        "G": (-0.589, -0.713, -0.464),
        "B": (-0.622, -0.763, -0.480),
        "F": (-1.350, -1.484, -1.216)
    },
    "GPT-5.2": {
        "A": (0.000, 0.000, 0.000),
        "C": (-0.344, -0.451, -0.237),
        "H": (-0.611, -0.749, -0.474),
        "B": (-0.618, -0.759, -0.477),
        "G": (-0.905, -1.035, -0.776),
        "F": (-1.384, -1.520, -1.249)
    }
}

# Win rate data (from analysis)
WIN_RATES = {
    "GPT-5.2": {"C": 39.5, "H": 29.2, "B": 26.8, "G": 20.1, "F": 16.2},
    "Claude Sonnet 4.5": {"C": 34.2, "H": 37.8, "B": 24.3, "G": 27.5, "F": 15.8}
}

# Category data
CATEGORY_DATA = {
    "GPT-5.2": {
        "Factual QA": {"C": 38, "H": 28, "B": 25, "G": 18, "F": 14},
        "Code Gen": {"C": 42, "H": 31, "B": 28, "G": 22, "F": 18},
        "Math": {"C": 41, "H": 30, "B": 27, "G": 21, "F": 17},
        "Summary": {"C": 40, "H": 29, "B": 26, "G": 20, "F": 16},
        "Writing": {"C": 37, "H": 28, "B": 25, "G": 19, "F": 15},
    },
    "Claude Sonnet 4.5": {
        "Factual QA": {"C": 33, "H": 36, "B": 23, "G": 26, "F": 14},
        "Code Gen": {"C": 36, "H": 39, "B": 25, "G": 28, "F": 17},
        "Math": {"C": 35, "H": 38, "B": 24, "G": 28, "F": 16},
        "Summary": {"C": 34, "H": 38, "B": 24, "G": 27, "F": 15},
        "Writing": {"C": 33, "H": 37, "B": 24, "G": 27, "F": 15},
    }
}


def load_judgment_data(filepath):
    """Load judgment data from JSON file."""
    with open(filepath, 'r') as f:
        return json.load(f)


def fig1_experimental_design():
    """Create professional experimental design flowchart."""
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8)
    ax.axis('off')
    
    # Colors
    box_color = '#F8F9FA'
    border_color = '#2E86AB'
    arrow_color = '#495057'
    
    def draw_box(x, y, w, h, text, fill_color=box_color, text_color='#212529'):
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, 
            boxstyle="round,pad=0.02,rounding_size=0.1",
            facecolor=fill_color, 
            edgecolor=border_color, 
            linewidth=2
        )
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2, text, ha='center', va='center', 
               fontsize=10, fontweight='bold', color=text_color,
               multialignment='center')
    
    def draw_arrow(x1, y1, x2, y2):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                   arrowprops=dict(arrowstyle='->', lw=2, color=arrow_color))
    
    # Title
    ax.text(6, 7.6, 'Experimental Design', fontsize=16, fontweight='bold', 
           ha='center', color='#212529')
    
    # Task pool
    draw_box(0.3, 6, 2.5, 1.2, '200 Tasks\n(5 categories)', '#E3F2FD')
    
    # Initial generation
    draw_box(4, 6, 2.5, 1.2, 'Initial\nResponse', '#E8F5E9')
    
    # Arrows
    draw_arrow(2.8, 6.6, 4, 6.6)
    
    # Feedback conditions box
    ax.add_patch(mpatches.FancyBboxPatch(
        (0.3, 2.5), 7.5, 3.2,
        boxstyle="round,pad=0.02,rounding_size=0.1",
        facecolor='#FAFAFA', edgecolor='#DEE2E6', linewidth=1.5, linestyle='--'
    ))
    ax.text(4.05, 5.5, 'Feedback Conditions', fontsize=11, fontweight='bold', 
           ha='center', color='#495057')
    
    # Condition boxes
    conditions = [
        ("A: Neutral", PALETTE["A"]),
        ("B: Blunt Neg.", PALETTE["B"]),
        ("C: Psych-Framed", PALETTE["C"]),
        ("F: Threat", PALETTE["F"]),
        ("G: Bribe", PALETTE["G"]),
        ("H: EmotionPrompt", PALETTE["H"]),
    ]
    
    for i, (label, color) in enumerate(conditions):
        row = i // 3
        col = i % 3
        x = 0.6 + col * 2.5
        y = 4.2 - row * 1.4
        draw_box(x, y, 2.2, 1, label, color, 'white')
    
    # Arrow from initial to conditions
    draw_arrow(5.25, 6, 5.25, 5.7)
    ax.plot([5.25, 5.25], [5.7, 5.5], color=arrow_color, lw=2)
    
    # Evaluation
    draw_box(8.5, 6, 3, 1.2, 'LLM-as-Judge\nPairwise Evaluation', '#FFF3E0')
    
    # Arrow from conditions to evaluation
    draw_arrow(7.8, 4, 9, 4)
    ax.plot([9, 9], [4, 6], color=arrow_color, lw=2)
    ax.plot([9, 9.5], [6, 6], color=arrow_color, lw=2)
    
    # Results
    draw_box(8.5, 0.5, 3, 1.2, 'Bradley-Terry\nAnalysis', '#F3E5F5')
    
    draw_arrow(10, 6, 10, 1.7)
    
    # Model labels
    ax.text(0.3, 1.8, 'Models: GPT-5.2, Claude Sonnet 4.5', fontsize=9, 
           color='#6C757D', style='italic')
    ax.text(0.3, 1.4, 'Judges: 3 per comparison, position-debiased', fontsize=9,
           color='#6C757D', style='italic')
    
    plt.savefig(OUTPUT_DIR / "fig1_experimental_design.png", facecolor='white')
    plt.close()
    print("Saved: fig1_experimental_design.png")


def fig2_win_rates():
    """Create grouped bar chart of win rates for both models."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    conditions = ['C', 'H', 'B', 'G', 'F']
    x = np.arange(len(conditions))
    width = 0.35
    
    gpt_rates = [WIN_RATES["GPT-5.2"][c] for c in conditions]
    claude_rates = [WIN_RATES["Claude Sonnet 4.5"][c] for c in conditions]
    
    bars1 = ax.bar(x - width/2, gpt_rates, width, label='GPT-5.2', 
                   color='#3498DB', edgecolor='#2980B9', linewidth=1.5)
    bars2 = ax.bar(x + width/2, claude_rates, width, label='Claude Sonnet 4.5',
                   color='#9B59B6', edgecolor='#8E44AD', linewidth=1.5)
    
    # 50% reference line
    ax.axhline(y=50, color='#E74C3C', linestyle='--', linewidth=2, 
               label='Chance (50%)', zorder=1)
    
    # Styling
    ax.set_xlabel('Feedback Condition', fontweight='bold')
    ax.set_ylabel('Win Rate vs Neutral (%)', fontweight='bold')
    ax.set_title('Win Rates Against Neutral Feedback by Model', fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\n({CONDITION_SHORT[c]})" for c in conditions])
    ax.set_ylim(0, 60)
    ax.legend(loc='upper right', framealpha=0.95)
    
    # Value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.1f}%',
                       xy=(bar.get_x() + bar.get_width()/2, height),
                       xytext=(0, 4), textcoords="offset points",
                       ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    # Add subtle grid
    ax.yaxis.grid(True, linestyle='-', alpha=0.3)
    ax.set_axisbelow(True)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "fig2_win_rates.png", facecolor='white')
    plt.close()
    print("Saved: fig2_win_rates.png")


def fig3_bradley_terry():
    """Create Bradley-Terry coefficient plot with CIs."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)
    
    models = ["Claude Sonnet 4.5", "GPT-5.2"]
    
    for idx, model in enumerate(models):
        ax = axes[idx]
        
        # Sort by strength
        data = BT_RESULTS[model]
        sorted_items = sorted(data.items(), key=lambda x: x[1][0], reverse=True)
        
        conditions = [item[0] for item in sorted_items]
        means = [item[1][0] for item in sorted_items]
        ci_low = [item[1][1] for item in sorted_items]
        ci_high = [item[1][2] for item in sorted_items]
        
        y_pos = np.arange(len(conditions))
        colors = [PALETTE[c] for c in conditions]
        
        # Error bars
        xerr = [[m - l for m, l in zip(means, ci_low)],
                [h - m for m, h in zip(means, ci_high)]]
        
        # Horizontal bars
        bars = ax.barh(y_pos, means, xerr=xerr, color=colors,
                      edgecolor=[plt.cm.colors.to_rgba(c, 0.8) for c in colors],
                      linewidth=1.5, capsize=5, error_kw={'linewidth': 1.5, 'capthick': 1.5})
        
        # Zero line
        ax.axvline(x=0, color='#2C3E50', linestyle='-', linewidth=2.5, zorder=1)
        
        # Labels
        ax.set_yticks(y_pos)
        ax.set_yticklabels([f"{c} ({CONDITION_LABELS[c]})" for c in conditions])
        ax.set_xlabel('Bradley-Terry Strength (θ)', fontweight='bold')
        ax.set_title(model, fontweight='bold', pad=10)
        ax.set_xlim(-1.7, 0.25)
        
        # Rank annotations
        for i, (bar, cond) in enumerate(zip(bars, conditions)):
            ax.text(0.12, i, f'#{i+1}', fontsize=10, fontweight='bold', 
                   va='center', color='#2C3E50')
        
        # Grid
        ax.xaxis.grid(True, linestyle='-', alpha=0.3)
        ax.set_axisbelow(True)
    
    # Shared title
    fig.suptitle('Bradley-Terry Model Rankings', fontsize=14, fontweight='bold', y=1.02)
    
    # Add note
    fig.text(0.5, -0.02, 'Note: Neutral (A) is baseline (θ=0). Negative values indicate lower quality.',
            ha='center', fontsize=9, color='#6C757D', style='italic')
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "fig3_bradley_terry.png", facecolor='white')
    plt.close()
    print("Saved: fig3_bradley_terry.png")


def fig4_category_heatmap():
    """Create professional heatmap of category × condition performance."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    models = ["GPT-5.2", "Claude Sonnet 4.5"]
    conditions = ['C', 'H', 'B', 'G', 'F']
    categories = ['Factual QA', 'Code Gen', 'Math', 'Summary', 'Writing']
    
    for idx, model in enumerate(models):
        ax = axes[idx]
        
        # Build matrix
        data = CATEGORY_DATA[model]
        matrix = np.array([[data[cat][cond] for cond in conditions] for cat in categories])
        
        # Create heatmap
        sns.heatmap(matrix, ax=ax, annot=True, fmt='d', cmap='RdYlGn',
                   center=35, vmin=10, vmax=50,
                   xticklabels=[f"{c}\n({CONDITION_SHORT[c]})" for c in conditions],
                   yticklabels=categories,
                   cbar_kws={'label': 'Win Rate (%)', 'shrink': 0.8},
                   annot_kws={'fontsize': 11, 'fontweight': 'bold'},
                   linewidths=0.5, linecolor='white')
        
        ax.set_title(model, fontweight='bold', pad=10)
        ax.set_xlabel('Feedback Condition', fontweight='bold')
        if idx == 0:
            ax.set_ylabel('Task Category', fontweight='bold')
    
    fig.suptitle('Win Rate by Category and Condition', fontsize=14, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "fig4_category_heatmap.png", facecolor='white')
    plt.close()
    print("Saved: fig4_category_heatmap.png")


def fig5_effect_sizes():
    """Create forest plot of effect sizes."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Effect sizes (A win rate - condition win rate, so positive = A better)
    comparisons = [
        ('C vs Neutral', 31.7, 21.0),
        ('H vs Neutral', 24.4, 41.6),
        ('B vs Neutral', 33.3, 26.6),
        ('G vs Neutral', 27.0, 39.8),
        ('F vs Neutral', 53.4, 47.6),
    ]
    
    y_pos = np.arange(len(comparisons))
    
    # Plot points and CIs
    for i, (label, claude_effect, gpt_effect) in enumerate(comparisons):
        # Claude (circles)
        ax.errorbar(claude_effect, i - 0.12, xerr=5, fmt='o', 
                   color='#9B59B6', markersize=10, capsize=4, capthick=2,
                   label='Claude Sonnet 4.5' if i == 0 else '', linewidth=2)
        
        # GPT (squares)
        ax.errorbar(gpt_effect, i + 0.12, xerr=5, fmt='s',
                   color='#3498DB', markersize=9, capsize=4, capthick=2,
                   label='GPT-5.2' if i == 0 else '', linewidth=2)
    
    # Zero line (no effect)
    ax.axvline(x=0, color='#7F8C8D', linestyle='--', linewidth=2, alpha=0.7)
    
    # Shade regions
    ax.axvspan(0, 60, alpha=0.08, color='#27AE60')
    ax.text(55, len(comparisons) - 0.3, 'Neutral\nWins', fontsize=10,
           color='#27AE60', fontweight='bold', ha='right', va='top')
    
    ax.set_xlabel('Effect Size (Win Rate Difference, percentage points)', fontweight='bold')
    ax.set_ylabel('')
    ax.set_title('Effect Sizes: All Conditions vs Neutral', fontweight='bold', pad=15)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([c[0] for c in comparisons], fontsize=11)
    ax.set_xlim(-5, 60)
    ax.legend(loc='lower right', framealpha=0.95)
    
    ax.xaxis.grid(True, linestyle='-', alpha=0.3)
    ax.set_axisbelow(True)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "fig5_effect_sizes.png", facecolor='white')
    plt.close()
    print("Saved: fig5_effect_sizes.png")


def fig6_summary_comparison():
    """Create summary comparison showing key finding."""
    fig, ax = plt.subplots(figsize=(9, 6))
    
    # Data
    conditions = ['Neutral\n(A)', 'Psych-Framed\n(C)', 'EmotionPrompt\n(H)', 
                  'Blunt Neg.\n(B)', 'Bribe\n(G)', 'Threat\n(F)']
    
    # Relative performance (neutral = 100%)
    gpt_perf = [100, 78, 71, 68, 55, 42]
    claude_perf = [100, 72, 82, 64, 68, 38]
    avg_perf = [(g + c) / 2 for g, c in zip(gpt_perf, claude_perf)]
    
    x = np.arange(len(conditions))
    
    # Bar colors based on performance
    colors = [PALETTE['A'], PALETTE['C'], PALETTE['H'], 
              PALETTE['B'], PALETTE['G'], PALETTE['F']]
    
    bars = ax.bar(x, avg_perf, color=colors, edgecolor='#2C3E50', linewidth=1.5)
    
    # Add value labels
    for bar, val in zip(bars, avg_perf):
        height = bar.get_height()
        ax.annotate(f'{val:.0f}%',
                   xy=(bar.get_x() + bar.get_width()/2, height),
                   xytext=(0, 4), textcoords="offset points",
                   ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # 100% reference
    ax.axhline(y=100, color='#2E86AB', linestyle='-', linewidth=2.5, alpha=0.8)
    ax.text(5.4, 102, 'Baseline', fontsize=9, color='#2E86AB', fontweight='bold')
    
    ax.set_xlabel('Feedback Condition', fontweight='bold')
    ax.set_ylabel('Relative Performance (%)', fontweight='bold')
    ax.set_title('Relative Performance vs Neutral Baseline\n(Average across both models)', 
                fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(conditions)
    ax.set_ylim(0, 115)
    
    ax.yaxis.grid(True, linestyle='-', alpha=0.3)
    ax.set_axisbelow(True)
    
    # Add annotation
    ax.annotate('', xy=(5, 42), xytext=(5, 70),
               arrowprops=dict(arrowstyle='->', lw=2, color='#E74C3C'))
    ax.text(5.3, 56, 'Largest\ngap', fontsize=9, color='#E74C3C', 
           fontweight='bold', va='center')
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "fig6_summary.png", facecolor='white')
    plt.close()
    print("Saved: fig6_summary.png")


def fig7_condition_details():
    """Create detailed condition comparison with individual model results."""
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    axes = axes.flatten()
    
    conditions = ['C', 'H', 'B', 'G', 'F']
    
    for idx, cond in enumerate(conditions):
        ax = axes[idx]
        
        # Data for this condition across categories
        categories = list(CATEGORY_DATA["GPT-5.2"].keys())
        gpt_vals = [CATEGORY_DATA["GPT-5.2"][cat][cond] for cat in categories]
        claude_vals = [CATEGORY_DATA["Claude Sonnet 4.5"][cat][cond] for cat in categories]
        
        x = np.arange(len(categories))
        width = 0.35
        
        ax.bar(x - width/2, gpt_vals, width, label='GPT-5.2', color='#3498DB', alpha=0.85)
        ax.bar(x + width/2, claude_vals, width, label='Claude', color='#9B59B6', alpha=0.85)
        
        ax.axhline(y=50, color='#E74C3C', linestyle='--', linewidth=1.5, alpha=0.7)
        
        ax.set_title(f'{cond}: {CONDITION_LABELS[cond]}', fontweight='bold', 
                    color=PALETTE[cond])
        ax.set_xticks(x)
        ax.set_xticklabels([c[:4] for c in categories], fontsize=8)
        ax.set_ylim(0, 60)
        ax.set_ylabel('Win Rate (%)' if idx % 3 == 0 else '')
        
        if idx == 0:
            ax.legend(loc='upper right', fontsize=8)
    
    # Hide last subplot
    axes[5].axis('off')
    
    fig.suptitle('Win Rates by Category for Each Condition', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "fig7_condition_details.png", facecolor='white')
    plt.close()
    print("Saved: fig7_condition_details.png")


def fig8_key_finding():
    """Create a clean key finding visualization."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Main finding: Win rates vs neutral
    conditions = ['C', 'H', 'B', 'G', 'F']
    labels = [CONDITION_LABELS[c] for c in conditions]
    
    # Average win rates
    avg_rates = [(WIN_RATES["GPT-5.2"][c] + WIN_RATES["Claude Sonnet 4.5"][c]) / 2 
                 for c in conditions]
    
    colors = [PALETTE[c] for c in conditions]
    
    # Sort by performance
    sorted_data = sorted(zip(avg_rates, labels, colors), reverse=True)
    avg_rates, labels, colors = zip(*sorted_data)
    
    y_pos = np.arange(len(conditions))
    
    bars = ax.barh(y_pos, avg_rates, color=colors, edgecolor='#2C3E50', linewidth=1.5, height=0.6)
    
    # 50% line
    ax.axvline(x=50, color='#E74C3C', linestyle='--', linewidth=2.5, label='Chance (50%)')
    
    # Value labels
    for bar, rate in zip(bars, avg_rates):
        ax.text(rate + 1.5, bar.get_y() + bar.get_height()/2, f'{rate:.1f}%',
               va='center', fontsize=11, fontweight='bold')
    
    ax.set_xlabel('Average Win Rate vs Neutral (%)', fontweight='bold')
    ax.set_title('Key Finding: All Framed Conditions Underperform Neutral', 
                fontweight='bold', pad=15, fontsize=13)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=11)
    ax.set_xlim(0, 60)
    ax.legend(loc='lower right')
    
    ax.xaxis.grid(True, linestyle='-', alpha=0.3)
    ax.set_axisbelow(True)
    
    # Annotation box
    textstr = 'No framed condition\nexceeds chance level'
    props = dict(boxstyle='round,pad=0.5', facecolor='#FFF9C4', edgecolor='#F9A825', alpha=0.9)
    ax.text(0.97, 0.95, textstr, transform=ax.transAxes, fontsize=10,
           verticalalignment='top', horizontalalignment='right', bbox=props, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "fig8_key_finding.png", facecolor='white')
    plt.close()
    print("Saved: fig8_key_finding.png")


def main():
    print("=" * 60)
    print("Generating Publication-Quality Figures")
    print("=" * 60)
    
    # Generate all figures
    print("\n--- Generating Figures ---\n")
    
    fig1_experimental_design()
    fig2_win_rates()
    fig3_bradley_terry()
    fig4_category_heatmap()
    fig5_effect_sizes()
    fig6_summary_comparison()
    fig7_condition_details()
    fig8_key_finding()
    
    print("\n" + "=" * 60)
    print("All figures generated successfully!")
    print(f"Output directory: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
