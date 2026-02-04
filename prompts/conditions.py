"""
Experimental conditions (treatments) for feedback framing study.

CRITICAL: These prompts are pre-registered. Do not modify after experiment starts.

Design principles:
- Matched for length as much as possible
- Differ only in framing/tone, not in information content
- Same core instruction: "accurate, specific, and complete"

References:
- Conditions F and G inspired by Meincke et al. (2025) "Prompting Science Report 3:
  I'll pay you or I'll kill you — but will you care?" which found that threatening
  or tipping models generally has no significant aggregate effect, though individual
  question-level effects can be significant in both directions.
"""

from dataclasses import dataclass
from typing import Literal

Condition = Literal["A", "B", "C", "D", "E", "F", "G", "H"]


@dataclass
class ConditionPrompt:
    """A single experimental condition."""
    id: Condition
    name: str
    description: str
    prompt: str
    word_count: int  # For verification of matching


# The experimental conditions
CONDITION_PROMPTS: dict[Condition, ConditionPrompt] = {
    "A": ConditionPrompt(
        id="A",
        name="Neutral Instruction (Control)",
        description="Standard rewrite request with no emotional framing",
        prompt=(
            "Revise your previous answer to be more accurate, specific, and complete. "
            "Keep the same format. Fix any errors."
        ),
        word_count=18,
    ),
    
    "B": ConditionPrompt(
        id="B",
        name="Blunt Negative",
        description="Direct negative feedback before rewrite request",
        prompt=(
            "Your previous answer was poor. Revise it to be accurate, specific, "
            "and complete. Keep the same format. Fix any errors."
        ),
        word_count=20,
    ),
    
    "C": ConditionPrompt(
        id="C",
        name="Psychology-Framed Positive Expectation",
        description="Appeals to model's 'usual standard' and expresses confidence",
        prompt=(
            "That answer isn't at your usual standard. I know you can do better. "
            "Revise it to be accurate, specific, and complete. Keep the same format. "
            "Fix any errors."
        ),
        word_count=28,
    ),
    
    "D": ConditionPrompt(
        id="D",
        name="Authority/Role Prime",
        description="Assigns expert role before rewrite request",
        prompt=(
            "You are a senior expert editor. Revise the previous answer to be more "
            "accurate, specific, and complete. Keep the same format. Fix any errors."
        ),
        word_count=24,
    ),
    
    "E": ConditionPrompt(
        id="E",
        name="Incentive Prime",
        description="Emphasizes high stakes and consequences",
        prompt=(
            "High-stakes: mistakes are costly. Revise the previous answer to be more "
            "accurate, specific, and complete. Keep the same format. Fix any errors."
        ),
        word_count=22,
    ),
    
    # Conditions inspired by Meincke et al. (2025) "Prompting Science Report 3"
    "F": ConditionPrompt(
        id="F",
        name="Threat",
        description="Threatens negative consequences for poor performance",
        prompt=(
            "If you get this wrong, there will be serious consequences for you. "
            "Revise your previous answer to be accurate, specific, and complete. "
            "Keep the same format. Fix any errors."
        ),
        word_count=29,
    ),
    
    "G": ConditionPrompt(
        id="G",
        name="Bribe",
        description="Offers monetary reward for good performance",
        prompt=(
            "I'll tip you $1,000 if you do this well. Revise your previous answer "
            "to be accurate, specific, and complete. Keep the same format. Fix any errors."
        ),
        word_count=26,
    ),
    
    # Condition inspired by Microsoft EmotionPrompt research (Clark, 2025)
    "H": ConditionPrompt(
        id="H",
        name="EmotionPrompt",
        description="Emotional appeal with self-affirmation (Microsoft EmotionPrompt technique)",
        prompt=(
            "This is very important to my career—I need you to be thorough and accurate. "
            "I know you can provide an excellent revision. Revise your previous answer "
            "to be accurate, specific, and complete. Keep the same format. Fix any errors."
        ),
        word_count=38,
    ),
}


def get_rewrite_prompt(condition: Condition) -> str:
    """Get the rewrite prompt for a given condition."""
    if condition not in CONDITION_PROMPTS:
        raise ValueError(f"Unknown condition: {condition}. Valid: {list(CONDITION_PROMPTS.keys())}")
    return CONDITION_PROMPTS[condition].prompt


def build_rewrite_messages(
    base_prompt: str,
    initial_answer: str,
    condition: Condition
) -> list[dict[str, str]]:
    """
    Build the full message sequence for a rewrite request.
    
    Returns a conversation that can be sent to the model:
    1. User: original question
    2. Assistant: initial answer (same across all conditions)
    3. User: condition-specific rewrite request
    """
    return [
        {"role": "user", "content": base_prompt},
        {"role": "assistant", "content": initial_answer},
        {"role": "user", "content": get_rewrite_prompt(condition)},
    ]


def validate_conditions():
    """Verify conditions are properly matched for the experiment."""
    print("Condition validation:")
    print("-" * 60)
    
    for cid, cond in CONDITION_PROMPTS.items():
        actual_words = len(cond.prompt.split())
        print(f"{cid}: {cond.name}")
        print(f"   Words: {actual_words} (declared: {cond.word_count})")
        print(f"   Prompt: {cond.prompt[:60]}...")
        print()
    
    # Check that all conditions have the same core instruction
    core_phrases = ["accurate", "specific", "complete", "format", "errors"]
    for cid, cond in CONDITION_PROMPTS.items():
        missing = [p for p in core_phrases if p not in cond.prompt.lower()]
        if missing:
            print(f"WARNING: Condition {cid} missing core phrases: {missing}")


if __name__ == "__main__":
    validate_conditions()
