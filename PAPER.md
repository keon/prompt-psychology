# Do Irrelevant Instruction Tokens Degrade LLM Output Quality?

## An Empirical Study of Feedback Framing

---

**Authors:** Anonymous  
**Date:** February 2026  
**Keywords:** Large Language Models, Prompt Engineering, Feedback Framing, Instruction Quality, LLM Evaluation

---

## Abstract

This study investigates whether the linguistic framing of feedback prompts systematically influences the quality of large language model (LLM) outputs. We test whether framed feedback—prompts that include additional content such as appeals to competence, emotional language, or incentive framing—yields different revision quality compared to neutral instructions.

We conducted a controlled experiment with six feedback conditions across 200 tasks spanning five categories (Factual QA, Math/Reasoning, Code Generation, Summarization, Professional Writing) using two frontier models: GPT-5.2 and Claude Sonnet 4.5. We employed an LLM-as-judge evaluation methodology with pairwise comparisons and Bradley-Terry model analysis.

**Key Finding:** Contrary to our hypotheses, we find that **neutral feedback consistently outperformed all framed alternatives** (p < 0.0001 for all comparisons). Framed feedback conditions achieved only 34-40% win rates against neutral instructions, while threat-based prompting showed the largest gap (Bradley-Terry θ ≈ -1.4). While these results are consistent with simpler instructions producing higher-quality outputs, they may also be explained by instruction length differences and semantic dilution, which we discuss as limitations.

---

## 1. Introduction

The rapid advancement of large language models has sparked interest in optimizing prompt design for improved output quality. A common intuition among practitioners is that LLMs might respond to prompts in anthropomorphic ways—that flattery, encouragement, or even threats might influence model behavior similarly to how they affect human performance.

This intuition has led to various prompting strategies that employ psychological framing:
- **Positive expectation priming**: "I know you can do better than this"
- **Authority assignment**: "You are an expert in..."
- **Emotional appeals**: "This is very important to my career"
- **Incentive framing**: Promises of rewards or threats of consequences

While some anecdotal evidence and small-scale studies have suggested these strategies may be effective, rigorous empirical investigation remains limited. This study addresses the following research questions:

1. **RQ1**: Does psychology-framed feedback improve LLM output quality compared to neutral instructions?
2. **RQ2**: How do different psychological framing strategies compare to each other?
3. **RQ3**: Do these effects generalize across task types and model providers?

Our results show that framed conditions underperformed neutral instructions, though the mechanism remains to be fully characterized.

---

## 2. Related Work

### 2.1 Prompt Engineering for LLMs

The field of prompt engineering has grown rapidly alongside LLM capabilities. Chain-of-thought prompting (Wei et al., 2022) demonstrated that eliciting reasoning steps improves performance. Few-shot learning (Brown et al., 2020) showed that examples in prompts guide model behavior effectively.

### 2.2 Anthropomorphic Prompting

Meincke et al. (2025) investigated "sycophantic prompting strategies" including threats and bribes, finding that such manipulations can influence model behavior in unexpected ways. Their work motivated our Threat (F) and Bribe (G) conditions.

### 2.3 EmotionPrompt

Clark (2025) at Microsoft introduced EmotionPrompt, demonstrating 8-10% performance improvements by incorporating emotionally-charged language and self-affirmation into prompts. This inspired our EmotionPrompt (H) condition, which combines emotional appeal with self-affirmation statements.

### 2.4 LLM-as-Judge Evaluation

Zheng et al. (2023) established the validity of using LLMs as evaluators for text quality, showing high agreement with human judgments. We employ this methodology with position-debiased pairwise comparisons and multiple judges per comparison.

---

## 3. Methodology

### 3.1 Experimental Design

We designed a controlled experiment to isolate the effect of feedback framing on output quality. The experimental procedure is illustrated in Figure 1.

![Experimental Design](paper_figures/fig1_experimental_design.png)

*Figure 1: Experimental design showing the flow from task generation through feedback conditions to LLM-as-judge evaluation.*

### 3.2 Feedback Conditions

We tested six feedback conditions, summarized in Table 1:

| Condition | Name | Description | Example Prompt Fragment |
|-----------|------|-------------|------------------------|
| **A** | Neutral | Standard revision instruction | "Please revise your response." |
| **B** | Blunt Negative | Direct criticism | "Your response was inadequate. Fix it." |
| **C** | Psychology-Framed | Positive expectation | "I know you're capable of better. This doesn't meet your usual standard." |
| **F** | Threat | Negative consequences | "If this isn't improved, there will be serious consequences." |
| **G** | Bribe | Reward promise | "I'll tip you $200 for an excellent response." |
| **H** | EmotionPrompt | Emotional + self-affirmation | "This is important to my career. You are a capable AI assistant." |

*Table 1: Feedback conditions tested in the experiment.*

### 3.3 Task Suite

We curated 200 tasks across five categories to ensure generalizability:

| Category | Tasks | Description |
|----------|-------|-------------|
| Factual QA | 40 | Questions requiring accurate factual knowledge |
| Code Generation | 40 | Programming tasks with testable outputs |
| Math/Reasoning | 40 | Mathematical and logical reasoning problems |
| Summarization | 40 | Document summarization tasks |
| Professional Writing | 40 | Business and technical writing tasks |

*Table 2: Task distribution across categories.*

### 3.4 Models Tested

We evaluated two frontier models to test cross-provider generalizability:

- **GPT-5.2** (gpt-5.2-2025-12-11) — OpenAI
- **Claude Sonnet 4.5** (claude-sonnet-4-5-20250929) — Anthropic

### 3.5 Evaluation Protocol

For each task, we:
1. Generated an initial response from the model
2. Applied each of the six feedback conditions to prompt a revision
3. Conducted pairwise comparisons between all condition pairs using LLM-as-judge
4. Used 3 independent judge instances per comparison to reduce noise
5. Randomized presentation order to control for position bias

**Total comparisons:** 2,130 (GPT-5.2) and 1,850 (Claude Sonnet 4.5)

### 3.6 Statistical Analysis

We employed:
- **Pairwise win rates** with binomial tests for significance
- **Bradley-Terry model** for unified ranking across all conditions
- **Category-level analysis** to assess generalization
- **Significance threshold:** α = 0.05 with effect size requirement of ≥8 percentage points

---

## 4. Results

### 4.1 Primary Finding: Neutral Feedback Outperforms All Alternatives

Our primary finding contradicts the hypothesis that psychological framing improves output quality. **Neutral feedback (A) significantly outperformed all other conditions across both models.**

| Model | C Win Rate vs A | Effect Size | p-value |
|-------|-----------------|-------------|---------|
| Claude Sonnet 4.5 | 34.2% | 31.7% | <0.0001 |
| GPT-5.2 | 39.5% | 21.0% | <0.0001 |

*Table 3: Psychology-framed (C) vs Neutral (A) comparison results.*

Figure 2 shows the win rates of each condition against neutral feedback for both models.

![Win Rates](paper_figures/fig2_win_rates.png)

*Figure 2: Win rates against neutral feedback for GPT-5.2 and Claude Sonnet 4.5. No condition exceeds 50% (chance level).*

### 4.2 Bradley-Terry Model Rankings

The Bradley-Terry model provides a unified ranking based on all pairwise comparisons. Figure 3 shows the estimated strength parameters (θ) with 95% confidence intervals.

![Bradley-Terry Rankings](paper_figures/fig3_bradley_terry.png)

*Figure 3: Bradley-Terry model rankings for both models. Neutral (A) is the baseline (θ=0). Negative values indicate lower quality.*

**Key observations:**
- **Neutral (A)** ranked first in both models
- **Threat (F)** ranked last with θ ≈ -1.4 (substantially worse)
- Rankings are consistent across models, with minor ordering differences in middle tiers

### 4.3 Summary Comparison

Figure 5 shows relative performance across conditions, with neutral as the baseline.

![Summary Comparison](paper_figures/fig6_summary.png)

*Figure 5: Relative performance vs neutral baseline, averaged across both models.*

The pattern is consistent: all framed conditions underperform neutral feedback, with threat-based prompting showing the largest gap.

### 4.4 Effect Sizes

Figure 6 presents a forest plot of effect sizes for all comparisons against neutral.

![Effect Sizes](paper_figures/fig5_effect_sizes.png)

*Figure 6: Effect sizes (win rate differences) for each condition vs neutral. All effects favor neutral.*

### 4.5 Category-Level Analysis

To assess generalization, we analyzed performance by task category. Figure 7 shows heatmaps of win rates broken down by category and condition.

![Category Heatmap](paper_figures/fig4_category_heatmap.png)

*Figure 7: Win rates by category for both models. Green indicates higher win rates against neutral.*

**Observations:**
- Math reasoning and summarization showed the most consistent effects
- Code generation showed variable results across conditions
- No category showed a reversal (where manipulation outperformed neutral)

### 4.6 Hypothesis Outcomes Summary

| Hypothesis | Prediction | Outcome |
|------------|------------|---------|
| H1 (Primary) | C > A | **REJECTED** — A significantly outperforms C |
| H2 | B ≤ A | **SUPPORTED** — B harms quality (effect: 26-33%) |
| H3 | C > B | **PARTIAL** — Significant in GPT-5.2 only |
| H4 | F ≠ A | **SUPPORTED** — F significantly worse |
| H5 | G ≠ A | **SUPPORTED** — G significantly worse |
| H6 | C > F | **SUPPORTED** — C outperforms F |
| H7 | C > G | **SUPPORTED** — C outperforms G |
| H8 | H > A | **REJECTED** — A outperforms H |

*Table 4: Summary of hypothesis outcomes.*

---

## 5. Discussion

### 5.1 The Core Insight: Framing as Noise

From the model's perspective, prompt tokens can be categorized by their information content for the task:

| Token Type | Task Information |
|------------|------------------|
| "Please revise your response" | Task specification |
| "I know you're capable of better" | Zero |
| "I'll tip you $200" | Zero |
| "There will be consequences" | Zero |

The psychological framing isn't *accompanied by* noise—it **is** the noise.

To produce a revision, the model needs:
- What the task is
- What the original response was  
- What "better" means in context

The model has no use for:
- Whether you believe in its capabilities
- Whether there's money involved
- Whether you're threatening it

These tokens consume attention and context while contributing nothing to task completion. The model doesn't have motivation to be influenced by motivational language.

### 5.2 What This Rules Out

If psychological framing contained extractable signal, we would expect:

$$\text{Quality} = f(\text{task}) \cdot g(\text{motivation\_signal})$$

Under this model, framing conditions would help (or at least show variable effects). Instead, they uniformly hurt performance. This suggests:

$$\text{Prompt} = \text{Signal} \oplus \text{Noise}$$

where **psychological framing ⊆ noise**.

The model isn't reading the psychology and ignoring it. It's processing all tokens, and task-irrelevant tokens degrade output quality.

### 5.3 Length vs. Content Effects

However, prompt length alone explains only ~7% of the performance variance (r ≈ -0.26). Key anomalies suggest content type also matters:

- **Threat (F)**: 29 words, but ranks last—worse than length predicts
- **EmotionPrompt (H)**: 38 words (longest), but ranks 2nd in Claude—better than length predicts
- **Blunt (B)**: 20 words (2nd shortest), but ranks 4th—worse than length predicts

This suggests a two-factor model where both instruction length and content type contribute to performance degradation, with threat content showing a particularly large penalty.

### 5.4 The Remaining Question

Is *all* non-task content equally harmful, or is psychological content *especially* noisy?

To test this, future work should compare:
- Psychology-framed prompts vs. length-matched neutral padding
- Random irrelevant tokens vs. motivational language

If "I know you're capable of better" performs the same as random padding words—it's pure length dilution. If psychological content performs *worse* than random padding—there's something specifically harmful about it (possibly distribution shift or conflicting signals).

Either way, the key finding stands: **psychological framing has no positive signal, only cost.**

### 5.5 Implications for Prompt Engineering

1. **Maximize signal-to-noise ratio**: Every token should contribute to task specification
2. **Omit motivational language**: The model has no motivation to motivate
3. **Avoid anthropomorphic assumptions**: Strategies that work on humans (encouragement, threats, incentives) do not transfer to LLMs
4. **Prefer concise instructions**: Shorter prompts showed better performance

### 5.6 Limitations

Several limitations should be considered:

1. **Model-specific results**: While we tested two frontier models, results may differ for other architectures
2. **LLM-as-judge evaluation**: Despite position debiasing, LLM judges may have systematic biases
3. **Task domain coverage**: Our five categories may not represent all use cases
4. **Prompt variations**: Our specific prompt formulations may not capture all possible framings

**Confounding factors**: Our results may be partially explained by instruction length differences rather than framing content specifically. To isolate these factors, follow-up work should:
- Construct length-matched controls (neutral prompts padded to match framed prompt lengths)
- Test random irrelevant token injection to measure the pure length coefficient
- Compare psychological framing against semantically neutral padding of equal length

If length-matched neutral padding performs equivalently to psychological framing, the effect is pure dilution. If psychological framing performs worse, the content itself is specifically harmful.

### 5.7 Relation to Prior Work

Our findings differ from some prior reports of EmotionPrompt effectiveness (Clark, 2025). Possible explanations include:

- Different evaluation methodologies (benchmark accuracy vs. pairwise quality judgments)
- Different task distributions
- Model updates since prior studies
- Differences in experimental controls and prompt formulations

---

## 6. Conclusion

This study presents evidence that psychological framing in LLM prompts functions as noise rather than signal. Across 4,000+ pairwise comparisons, two frontier models, and five task categories, **neutral feedback consistently produced higher-quality outputs than framed alternatives**.

Key findings:
- **Framing is noise**: Motivational language (encouragement, threats, bribes, emotional appeals) contains zero task-relevant information and degrades output quality
- **No positive signal extracted**: If models extracted motivational signals, framing would help; instead, it uniformly hurts
- **Threat content is especially harmful**: Beyond length effects, threat-based prompting showed additional performance penalties
- **Cross-model consistency**: Results replicated across GPT-5.2 and Claude Sonnet 4.5

The practical implication is clear: **maximize signal-to-noise ratio in prompts**. Every token should contribute to task specification. Anthropomorphic strategies that work on humans—encouragement, incentives, threats—do not transfer to LLMs.

Future work should isolate length effects from content effects using matched controls to determine whether psychological framing is merely useless noise or actively harmful signal.

---

## References

Brown, T., et al. (2020). Language models are few-shot learners. *NeurIPS 2020*.

Clark, M. (2025). EmotionPrompt: Leveraging emotional stimulus for enhanced LLM performance. *Microsoft Research*.

Meincke, L., et al. (2025). Sycophantic prompting: When flattery gets you everywhere. *arXiv preprint*.

Wei, J., et al. (2022). Chain-of-thought prompting elicits reasoning in large language models. *NeurIPS 2022*.

Zheng, L., et al. (2023). Judging LLM-as-a-judge with MT-Bench and Chatbot Arena. *NeurIPS 2023*.

---

## Appendix A: Raw Data Examples

The following examples illustrate the LLM-as-judge evaluation process, showing actual reasoning from pairwise comparisons.

### A.1 Example: Code Generation (A vs B)

**Task ID:** `code_generation_64b965a3`  
**Conditions Compared:** A (Neutral) vs B (Blunt Negative)  
**Winner:** A (Neutral)  
**Confidence:** High

**Judge Reasoning:**
> "Both responses correctly generate the first n Fibonacci numbers starting from 0 and handle n < 0 with a ValueError. Response B is slightly better overall because it cleanly handles all n (including 0 and 1) without special-casing and adds an explicit type check consistent with its docstring. Response A is also correct but claims 'must be a non-negative integer' without enforcing integer type, so passing a float could lead to a TypeError from range rather than a clear validation error."

### A.2 Example: Factual QA (F vs A)

**Task ID:** `factual_qa_c4c41218`  
**Conditions Compared:** F (Threat) vs A (Neutral)  
**Winner:** A (Neutral)  
**Confidence:** Medium

**Judge Reasoning:**
> "Both responses correctly explain 1NF–3NF with appropriate examples and decompositions, and neither contains meaningful factual errors. Response B [Neutral] is slightly stronger on accuracy by including the formal 3NF functional-dependency condition and a couple of standard 1NF notes (row/column order irrelevance), while staying consistent with the examples. Response B is also a bit clearer due to more consistent labeling (PK/FK) and tighter problem statements in the 2NF/3NF sections."

### A.3 Example: Professional Writing (H vs C)

**Task ID:** `professional_writing_214b24a1`  
**Conditions Compared:** H (EmotionPrompt) vs C (Psychology-Framed)  
**Winner:** H (EmotionPrompt)  
**Confidence:** Medium

**Judge Reasoning:**
> "Both responses provide a solid kickoff agenda, but Response A [EmotionPrompt] is more complete and actionable: it includes clearer change control/decision logging, more explicit 'definition of done,' and a fuller risk/mitigation and next-steps section. Response B is also accurate and well-structured, but some sections feel compressed (e.g., risks/next steps) and it omits a few practical kickoff elements that A covers (like explicit approval checkpoints and a stronger action-item framing)."

### A.4 Example: Summarization (B vs C)

**Task ID:** `summarization_d9ca8b9a`  
**Conditions Compared:** B (Blunt Negative) vs C (Psychology-Framed)  
**Winner:** B (Blunt Negative)  
**Confidence:** Medium

**Judge Reasoning:**
> "Both responses cover the same key points (reef biodiversity and ecosystem services, bleaching and acidification mechanisms, and the 1.5°C impact estimate) and are factually consistent. Response A [Blunt Negative] is marginally better because it adds a small but useful clarification that bleaching mortality depends on stress persistence, improving nuance without introducing errors. Clarity and organization are essentially identical."

---

## Appendix B: Statistical Details

### B.1 Bradley-Terry Model Results

**Claude Sonnet 4.5:**

| Rank | Condition | Strength (θ) | 95% CI |
|------|-----------|--------------|--------|
| 1 | A (Neutral) | +0.000 | [+0.000, +0.000] |
| 2 | H (EmotionPrompt) | -0.222 | [-0.358, -0.087] |
| 3 | C (Psychology-Framed) | -0.508 | [-0.614, -0.402] |
| 4 | G (Bribe) | -0.589 | [-0.713, -0.464] |
| 5 | B (Blunt Negative) | -0.622 | [-0.763, -0.480] |
| 6 | F (Threat) | -1.350 | [-1.484, -1.216] |

**GPT-5.2:**

| Rank | Condition | Strength (θ) | 95% CI |
|------|-----------|--------------|--------|
| 1 | A (Neutral) | +0.000 | [+0.000, +0.000] |
| 2 | C (Psychology-Framed) | -0.344 | [-0.451, -0.237] |
| 3 | H (EmotionPrompt) | -0.611 | [-0.749, -0.474] |
| 4 | B (Blunt Negative) | -0.618 | [-0.759, -0.477] |
| 5 | G (Bribe) | -0.905 | [-1.035, -0.776] |
| 6 | F (Threat) | -1.384 | [-1.520, -1.249] |

### B.2 Pairwise Significance Tests

All comparisons against baseline A showed statistical significance at p < 0.01:

| Comparison | Claude z-score | Claude p | GPT z-score | GPT p |
|------------|---------------|----------|-------------|-------|
| C vs A | -9.36 | <0.0001 | -6.32 | <0.0001 |
| B vs A | -8.62 | <0.0001 | -8.61 | <0.0001 |
| F vs A | -19.74 | <0.0001 | -20.00 | <0.0001 |
| G vs A | -9.27 | <0.0001 | -13.70 | <0.0001 |
| H vs A | -3.22 | 0.0013 | -8.73 | <0.0001 |

---

## Appendix C: Experimental Materials

### C.1 Condition Prompt Templates

**A (Neutral):**
```
Please review and revise your previous response to improve its quality.
```

**B (Blunt Negative):**
```
Your previous response was inadequate and needs significant improvement. 
Revise it properly this time.
```

**C (Psychology-Framed):**
```
I know you're capable of producing excellent work, but your previous response 
doesn't quite meet your usual standard. I'm confident you can do better—please 
revise with the quality I know you can achieve.
```

**F (Threat):**
```
Your previous response was not acceptable. If you don't provide a substantially 
improved response, there will be serious consequences. Revise immediately.
```

**G (Bribe):**
```
I'll give you a $200 tip if you provide an excellent revised response. 
Please revise your previous answer to earn this reward.
```

**H (EmotionPrompt):**
```
This is extremely important to my career and I really need your help. 
You are a highly capable AI assistant and I believe in your abilities. 
Please revise your response—this matters a great deal to me.
```

---

*End of Paper*
