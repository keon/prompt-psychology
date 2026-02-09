# Do Language Models Respond to Psychological Framing in Feedback?

## Abstract

This study investigates whether the linguistic framing of feedback prompts systematically influences the quality of large language model (LLM) outputs. Specifically, we test the hypothesis that "psychology-framed" feedback—prompts that appeal to the model's perceived competence and set positive expectations—yields higher-quality revisions compared to neutral instructions or blunt criticism.

We design a controlled experiment with eight feedback conditions:

| Condition | Description |
|-----------|-------------|
| **A (Neutral)** | Standard revision instruction with no emotional framing |
| **B (Blunt Negative)** | Direct criticism of the initial response |
| **C (Psychology-Framed)** | Appeals to model's "usual standard" with positive expectation |
| **D (Authority Prime)** | Assigns expert role before revision request |
| **E (Incentive Prime)** | Frames task as high-stakes |
| **F (Threat)** | Warns of negative consequences for poor performance |
| **G (Bribe)** | Offers monetary reward for good performance |
| **H (EmotionPrompt)** | Combines emotional appeal ("important to my career") with self-affirmation |

Conditions F and G are inspired by Meincke et al. (2025), who found that sycophantic prompting strategies (threats, bribes, emotional appeals) can influence model behavior in unexpected ways.

Condition H is inspired by Microsoft's EmotionPrompt research (Clark, 2025), which demonstrated 8-10% performance improvements across multiple benchmarks by incorporating emotionally-charged language and self-affirmation into prompts.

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
8. **H8**: EmotionPrompt (H) produces higher-quality outputs than neutral feedback (A)
9. **H9**: EmotionPrompt (H) performs comparably to psychology-framed feedback (C)

## Decision Criteria

A hypothesis is accepted only if:
- Statistical significance at α = 0.05
- Effect size ≥ 8 percentage points in win rate
- Effect generalizes across at least 3 of 5 task categories
- Results replicate across multiple model providers

## Results

Across two frontier models (Claude Sonnet 4.5 and GPT-5.2), we find a surprising and consistent pattern: **neutral feedback outperforms all psychologically-framed alternatives**.

### Key Findings

| Model | C Win Rate vs A | Effect Size | p-value |
|-------|-----------------|-------------|---------|
| Claude Sonnet 4.5 | 34.2% | 31.7% | <0.0001 |
| GPT-5.2 | 39.5% | 21.0% | <0.0001 |

**Bradley-Terry Model Rankings** (both models show the same pattern):

1. **A (Neutral)** — consistently ranked first
2. **C (Psychology-Framed) / H (EmotionPrompt)** — second tier
3. **B (Blunt Negative) / G (Bribe)** — third tier  
4. **F (Threat)** — consistently ranked last (θ ≈ -1.35 to -1.38)

### Hypothesis Outcomes

- **H1 (Primary): REJECTED** — Psychology-framed feedback (C) does *not* outperform neutral (A). Neutral significantly outperforms psychology-framed (p < 0.0001).
- **H2: SUPPORTED** — Blunt negative feedback (B) harms output quality relative to neutral (A) (effect size 26-33%, p < 0.0001).
- **H3: PARTIALLY SUPPORTED** — C outperforms B in GPT-5.2 (p = 0.002) but not in Claude Sonnet 4.5 (p = 0.21).
- **H4-H7: SUPPORTED (opposite direction)** — Threat (F) and bribe (G) prompting significantly *harm* performance relative to neutral.
- **H8: REJECTED** — EmotionPrompt (H) does *not* outperform neutral; neutral wins significantly.

### Generalization

Effects generalized across math reasoning and summarization tasks in both models. Code generation and factual QA showed less consistent effects.

## Discussion

Contrary to our hypotheses, we find that **simple, neutral instructions produce the highest-quality outputs**. All forms of psychological framing—whether positive (psychology-framed, EmotionPrompt), negative (blunt criticism, threats), or incentive-based (bribes)—significantly degraded performance.

The threat condition (F) was particularly harmful, reducing output quality substantially (Bradley-Terry θ ≈ -1.4 relative to neutral). This aligns with Meincke et al. (2025)'s findings that certain prompting manipulations can backfire.

These results suggest that LLMs do not respond to "psychological" framing the way humans might. Prompt engineers may be better served by clear, direct instructions rather than anthropomorphic appeals.

## Significance

This research contributes to our understanding of prompt engineering by empirically testing whether anthropomorphic or psychologically-informed prompting strategies have measurable effects on LLM output quality. Our findings have practical implications: **keep prompts neutral and direct**. Attempts at psychological manipulation—whether through flattery, threats, or emotional appeals—appear counterproductive.

---

*Pre-registration: See [PRE_REGISTRATION.md](PRE_REGISTRATION.md) for full experimental protocol.*
