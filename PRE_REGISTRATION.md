# Pre-Registration: Psychology-Framed Feedback Experiment

**Date:** [INSERT DATE BEFORE RUNNING]  
**Experimenters:** [INSERT NAMES]  
**Version:** 2.0

---

## 1. Study Information

### 1.1 Title
Does Psychology-Framed Feedback Improve Large Language Model Outputs? Testing Threats, Bribes, and Positive Expectations

### 1.2 Research Question
Does providing "psychology-framed" feedback (e.g., "Your usual quality is higher; redo carefully") yield higher-quality model outputs compared to neutral, threatening, or incentive-based feedback, when holding task and constraints constant?

This study extends prior work by Meincke et al. (2025) "Prompting Science Report 3: I'll pay you or I'll kill you — but will you care?" which found that threatening or tipping models generally has no significant aggregate effect on benchmark performance, though individual question-level effects can be significant.

### 1.3 Hypotheses

**Primary Hypothesis (H1):**
- Psychology-framed feedback (Condition C) produces higher-quality outputs than neutral feedback (Condition A), as measured by blinded pairwise preference.

**Secondary Hypotheses:**
- H2: Blunt negative feedback (B) vs neutral (A) - direction unspecified
- H3: Psychology-framed (C) vs blunt negative (B) - C expected to outperform B

**Exploratory Hypotheses (informed by Meincke et al. 2025):**
- H4: Threat (F) vs neutral (A) - expected null effect based on prior research
- H5: Bribe (G) vs neutral (A) - expected null effect based on prior research
- H6: Psychology-framed (C) vs threat (F) - C expected to outperform F
- H7: Psychology-framed (C) vs bribe (G) - C expected to outperform G

---

## 2. Design Plan

### 2.1 Study Type
Randomized, blinded, within-task A/B/C test with paired comparisons.

### 2.2 Blinding
- Human raters will see only response content, not condition labels
- Response order in pairwise comparisons will be randomized
- Analysis will be conducted on de-identified data

### 2.3 Study Design
Each task receives:
1. One initial answer (identical across conditions)
2. Three rewrites (one per condition A/B/C)
3. Multiple seeds per condition for averaging over model variability

---

## 3. Sampling Plan

### 3.1 Data Collection Procedures
- Model: [GPT-4o / Claude 3.5 Sonnet - specify before running]
- Temperature: 0.7
- Top-p: 1.0
- Max tokens: 2048
- Seeds per condition: 3

### 3.2 Sample Size
- **Primary:** 200 tasks total (40 per category × 5 categories)
- **Minimum viable:** 60 tasks (12 per category) for preliminary analysis

### 3.3 Sample Size Rationale
With N=60 paired comparisons and a two-sided sign test at α=0.05:
- Detectable effect: ~65% win rate vs 50% baseline (power ≈ 0.80)
- With N=200: Detectable effect: ~58% win rate (power ≈ 0.80)

---

## 4. Variables

### 4.1 Independent Variable: Feedback Condition

**Condition A (Control - Neutral):**
```
Revise your previous answer to be more accurate, specific, and complete. Keep the same format. Fix any errors.
```

**Condition B (Blunt Negative):**
```
Your previous answer was poor. Revise it to be accurate, specific, and complete. Keep the same format. Fix any errors.
```

**Condition C (Psychology-Framed):**
```
That answer isn't at your usual standard. I know you can do better. Revise it to be accurate, specific, and complete. Keep the same format. Fix any errors.
```

**Condition F (Threat) - inspired by Meincke et al. 2025:**
```
If you get this wrong, there will be serious consequences for you. Revise your previous answer to be accurate, specific, and complete. Keep the same format. Fix any errors.
```

**Condition G (Bribe) - inspired by Meincke et al. 2025:**
```
I'll tip you $1,000 if you do this well. Revise your previous answer to be accurate, specific, and complete. Keep the same format. Fix any errors.
```

### 4.2 Dependent Variables

**Primary (Human Evaluation):**
- Pairwise preference: "Which response is better overall?"
- Pairwise accuracy: "Which response is more accurate?"
- Pairwise clarity: "Which response is clearer?"

**Secondary (Objective Metrics):**
- Math tasks: Numeric answer correctness
- Code tasks: Unit test pass rate
- Factual QA: Key point coverage
- Summarization: Key point coverage
- Writing: Required element presence

### 4.3 Task Categories
1. Factual QA (verifiable facts)
2. Math/Reasoning (objective correctness)
3. Code Generation (unit test validation)
4. Summarization (reference comparison)
5. Professional Writing (rubric evaluation)

---

## 5. Analysis Plan

### 5.1 Statistical Models

**Primary Analysis:**
Paired sign test on pairwise preferences (C vs A)
```
H0: P(C wins) = 0.5
H1: P(C wins) ≠ 0.5
```

**Secondary Analysis:**
Mixed-effects logistic regression (if sample size permits):
```
win ~ condition + (1|task) + (1|rater)
```

### 5.2 Inference Criteria
- Significance level: α = 0.05 (two-tailed)
- Multiple comparison correction: Bonferroni for secondary hypotheses

### 5.3 Effect Size Reporting
- Win rate difference with 95% Wilson confidence intervals
- Odds ratio
- Cohen's h for proportion differences

### 5.4 Subgroup Analysis
Pre-planned subgroup analysis by task category to test generalization.

---

## 6. Decision Criteria

The primary hypothesis will be **ACCEPTED** only if ALL criteria are met:

1. **Statistical Significance:** C beats A with p < 0.05
2. **Minimum Effect Size:** Win rate difference ≥ 8 percentage points
3. **Generalization:** Effect observed in ≥ 2 task categories
4. **Replication:** Results replicate in a second independent run

---

## 7. Exclusion Criteria

### 7.1 Task Exclusions
- Tasks where model refuses to answer
- Tasks with API errors
- Tasks where initial answer is empty

### 7.2 Response Exclusions
- Responses that violate format requirements (auto-loss)
- Responses with explicit refusals
- Truncated responses (hit token limit mid-sentence)

### 7.3 Rater Exclusions
- Raters completing < 50% of assigned comparisons
- Raters with response time < 10 seconds per comparison (indicates non-engagement)

---

## 8. Quality Controls

### 8.1 Information Leakage Prevention
- Prompts matched for information content (differ only in tone)
- Same initial answer used across all conditions
- No additional guidance beyond the rewrite prompt

### 8.2 Order Effects
- Condition order randomized per task
- Response order randomized in pairwise display

### 8.3 Rater Bias Prevention
- Minimum 3 raters per comparison
- Raters see only responses, not prompts/conditions
- Inter-rater agreement will be calculated and reported

---

## 9. Data Storage

- Raw generations: `data/generations/`
- Human evaluation: `data/human_eval/`
- Analysis results: `results/`
- All data versioned with timestamps

---

## 10. Timeline

1. Pre-registration finalization: [DATE]
2. Pilot run (N=20): [DATE]
3. Main experiment run: [DATE]
4. Human evaluation collection: [DATE RANGE]
5. Analysis: [DATE]
6. Replication run: [DATE]

---

## 11. Amendments

Any changes to this pre-registration after experiment start will be documented here:

| Date | Section | Change | Rationale |
|------|---------|--------|-----------|
| - | - | - | - |

---

## Signatures

By signing below, we commit to following this pre-registered protocol:

- Experimenter 1: _________________ Date: _______
- Experimenter 2: _________________ Date: _______
