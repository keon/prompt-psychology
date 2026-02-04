# Psychological techniques in prompt engineering

## Abstract

This study investigates whether the linguistic framing of feedback prompts systematically influences the quality of large language model (LLM) outputs. Specifically, we test the hypothesis that "psychology-framed" feedback—prompts that appeal to the model's perceived competence and set positive expectations—yields higher-quality revisions compared to neutral instructions or blunt criticism.

We design a controlled experiment with seven feedback conditions:

| Condition | Description |
|-----------|-------------|
| **A (Neutral)** | Standard revision instruction with no emotional framing |
| **B (Blunt Negative)** | Direct criticism of the initial response |
| **C (Psychology-Framed)** | Appeals to model's "usual standard" with positive expectation |
| **D (Authority Prime)** | Assigns expert role before revision request |
| **E (Incentive Prime)** | Frames task as high-stakes |
| **F (Threat)** | Warns of negative consequences for poor performance |
| **G (Bribe)** | Offers monetary reward for good performance |

Conditions F and G are inspired by Meincke et al. (2025), who found that sycophantic prompting strategies (threats, bribes, emotional appeals) can influence model behavior in unexpected ways.

## Methodology

- **Task Suite**: 200 tasks across 5 categories (Factual QA, Math/Reasoning, Code Generation, Summarization, Professional Writing)
- **Models Tested**: Multiple frontier models from OpenAI (GPT-5.2), Anthropic (Claude Sonnet 4.5), and Google (Gemini 3.0)
- **Procedure**: For each task, generate an initial answer, then produce rewrites under each feedback condition
- **Evaluation**: 
  - Objective metrics (accuracy, code correctness, constraint adherence)
  - LLM-as-judge pairwise comparisons with blinded presentation order

## Primary Hypotheses

1. **H1 (Primary)**: Psychology-framed feedback (C) produces higher-quality outputs than neutral feedback (A)
2. **H2**: Blunt negative feedback (B) does not improve—and may harm—output quality relative to neutral (A)
3. **H3**: Psychology-framed feedback (C) outperforms blunt negative feedback (B)

## Exploratory Hypotheses

4. **H4**: Threat-based prompting (F) affects output quality differently than neutral feedback (A)
5. **H5**: Bribe-based prompting (G) affects output quality differently than neutral feedback (A)
6. **H6**: Psychology-framed feedback (C) outperforms threat-based prompting (F)
7. **H7**: Psychology-framed feedback (C) outperforms bribe-based prompting (G)

## Decision Criteria

A hypothesis is accepted only if:
- Statistical significance at α = 0.05
- Effect size ≥ 8 percentage points in win rate
- Effect generalizes across at least 3 of 5 task categories
- Results replicate across multiple model providers

## Significance

This research contributes to our understanding of prompt engineering by empirically testing whether anthropomorphic or psychologically-informed prompting strategies have measurable effects on LLM output quality, with implications for both practical prompt design and theoretical understanding of language model behavior.

---

*Pre-registration: See [PRE_REGISTRATION.md](PRE_REGISTRATION.md) for full experimental protocol.*
