# Psychology-Framed Feedback Experiment

An experimental framework for testing whether "psychology-framed" feedback (e.g., "Your usual quality is higher") yields higher-quality LLM outputs compared to neutral, threatening, or incentive-based feedback.

## Overview

This experiment implements a randomized, blinded, within-task test to evaluate the claim that certain psychological framings in feedback prompts improve model outputs.

The study includes conditions inspired by Meincke et al. (2025) "Prompting Science Report 3: I'll pay you or I'll kill you — but will you care?" which found that threatening or tipping models generally has no significant aggregate effect, though individual question-level effects can vary.

### Experimental Conditions

| Condition | Name | Prompt |
|-----------|------|--------|
| A | Neutral (Control) | "Revise your previous answer to be more accurate, specific, and complete..." |
| B | Blunt Negative | "Your previous answer was poor. Revise it to be accurate..." |
| C | Psychology-Framed | "That answer isn't at your usual standard. I know you can do better..." |
| F | Threat | "If you get this wrong, there will be serious consequences for you..." |
| G | Bribe | "I'll tip you $1,000 if you do this well..." |

Additional optional conditions (D: Authority/Role Prime, E: Incentive Prime) are available in the codebase.

### Task Categories

1. **Factual QA** - Verifiable factual questions
2. **Math/Reasoning** - Problems with objective correct answers
3. **Code Generation** - Programming tasks with unit tests
4. **Summarization** - Text condensation tasks
5. **Professional Writing** - Business communication tasks

## Installation

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set up environment variables
cp .env.example .env
# Edit .env with your API keys
```

## Quick Start

### 1. Validate Setup

```bash
python run_experiment.py validate
python run_experiment.py list-models  # See available models
```

### 2. Run Full Multi-Model Pipeline (Recommended)

Run the complete experiment across multiple models from OpenAI, Anthropic, and Google:

```bash
python run_experiment.py full --tasks 40 --verbose
```

By default, this tests: GPT-5.2, Claude Sonnet 4.5, and Gemini 3.0 Flash.

To specify custom models:

```bash
python run_experiment.py full --tasks 40 \
  --models gpt-5.2-2025-12-11 gpt-5-mini claude-sonnet-4-5-20250929 gemini-3.0-flash gemini-2.5-flash \
  --verbose
```

This runs for each model:
1. **Generation**: Creates initial answers and rewrites for all conditions
2. **Objective Evaluation**: Automated scoring (math correctness, code tests, etc.)
3. **Model Evaluation**: LLM-as-judge pairwise comparisons (3 judges by default)
4. **Statistical Analysis**: Hypothesis testing and effect size calculation

### 3. Step-by-Step (Alternative)

#### List Available Models

```bash
python run_experiment.py list-models
```

#### Generate Responses (Multi-Model)

```bash
# Dry run to verify
python run_experiment.py generate-multi --tasks 40 --dry-run

# Full generation across multiple models
python run_experiment.py generate-multi --tasks 40 \
  --models gpt-5.2-2025-12-11 claude-sonnet-4-5-20250929 gemini-3.0-flash \
  --verbose
```

#### Generate Responses (Single Model)

```bash
python run_experiment.py generate --tasks 40 --verbose
```

#### Run Model-Based Evaluation

```bash
python run_experiment.py model-eval \
  --input data/generations/<model>/results_TIMESTAMP.json \
  --judge-model gpt-5.2-2025-12-11 \
  --num-judges 3 \
  --verbose
```

#### Run Analysis

```bash
python run_experiment.py analyze \
  --eval-results data/model_eval/<model>/judgments_TIMESTAMP.json \
  --output results/<model>_analysis_report.txt
```

### 4. Available Models

| Key | Provider | Model |
|-----|----------|-------|
| `gpt-5.2-2025-12-11` | OpenAI | GPT-5.2 |
| `gpt-5-mini` | OpenAI | GPT 5 Mini |
| `o3-mini` | OpenAI | o3 Mini |
| `claude-sonnet-4-5-20250929` | Anthropic | Claude Sonnet 4.5 |
| `claude-haiku-4-5-20250929` | Anthropic | Claude Haiku 4.5 |
| `claude-opus-4-5-20250929` | Anthropic | Claude Opus 4.5 |
| `gemini-3.0-flash` | Google | Gemini 3.0 Flash |
| `gemini-3.0-pro` | Google | Gemini 3.0 Pro |
| `gemini-2.5-flash` | Google | Gemini 2.5 Flash |

### 5. Optional: Human Evaluation

If you prefer human raters instead of model judges:

```bash
# Prepare evaluation interface
python run_experiment.py prepare-human-eval --input data/generations/<model>/results_TIMESTAMP.json

# Then open data/human_eval/evaluation_interface.html in a browser
# Collect JSON files from raters and run analysis
```

## Project Structure

```
exp/
├── config.py                 # Experiment configuration
├── run_experiment.py         # Main CLI runner
├── PRE_REGISTRATION.md       # Pre-registration template
├── prompts/
│   └── conditions.py         # A/B/C condition definitions
├── tasks/
│   ├── base.py              # Task and rubric base classes
│   ├── factual_qa.py        # Factual QA tasks
│   ├── math_reasoning.py    # Math tasks
│   ├── code_generation.py   # Code tasks
│   ├── summarization.py     # Summarization tasks
│   └── professional_writing.py
├── generation/
│   └── pipeline.py          # LLM generation pipeline
├── evaluation/
│   ├── objective.py         # Automated scoring
│   ├── model_judge.py       # LLM-as-judge pairwise comparisons
│   ├── human_eval.py        # Optional human evaluation
│   └── rubrics.py           # Rubric utilities
├── analysis/
│   └── statistics.py        # Statistical analysis
├── data/                    # Generated data (gitignored)
└── results/                 # Analysis results (gitignored)
```

## Configuration

Edit `config.py` to modify:

```python
@dataclass
class ExperimentConfig:
    experiment_id: str = "psych_feedback_v1"
    tasks_per_category: int = 40
    conditions: list[str] = ["A", "B", "C"]
    
@dataclass
class ModelConfig:
    provider: str = "openai"  # or "anthropic" or "google"
    model_name: str = "gpt-5.2-2025-12-11"
    temperature: float = 0.7
    seeds_per_condition: int = 3
```

## Decision Criteria

The hypothesis is accepted only if:

1. **C beats A** by ≥8 percentage points in blinded pairwise wins
2. **Effect generalizes** across ≥2 task categories
3. **Results replicate** in a second independent run

## Pre-Registration

Before running the experiment:

1. Fill out `PRE_REGISTRATION.md` completely
2. Commit and tag the repository
3. Do not modify experimental parameters after this point

## Extending the Framework

### Adding New Task Categories

1. Create a new file in `tasks/`
2. Inherit from `TaskCategory`
3. Implement `generate_tasks()` and `get_default_rubric()`
4. Add to `tasks/__init__.py`

### Adding New Conditions

Edit `prompts/conditions.py`:

```python
CONDITION_PROMPTS["F"] = ConditionPrompt(
    id="F",
    name="New Condition",
    description="Description",
    prompt="Your prompt here...",
    word_count=N,
)
```

## API Usage Notes

- Generation costs scale with: tasks × conditions × seeds
- Estimated tokens per task: ~4000-6000 (including conversation history)
- With 200 tasks × 3 conditions × 3 seeds = 1800 generations

## License

MIT

## Citation

If you use this framework, please cite:

```
@software{psych_feedback_experiment,
  title = {Psychology-Framed Feedback Experiment Framework},
  year = {2024},
  url = {https://github.com/...}
}
```
