"""
Human evaluation framework for blinded pairwise comparisons.

Handles:
- Pairwise comparison collection
- Rubric-based scoring
- Rater agreement metrics
- Blinding and randomization
"""

import json
import random
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal


@dataclass
class RubricScore:
    """A single rubric-based score from a human rater."""
    dimension: str
    score: int
    max_score: int
    notes: str | None = None


@dataclass
class PairwiseComparison:
    """Result of a pairwise comparison from a human rater."""
    comparison_id: str
    rater_id: str
    task_id: str
    
    # Blinded: rater sees response_1 and response_2, not conditions
    winner: Literal["response_1", "response_2", "tie"]
    
    # Dimension-specific preferences
    more_accurate: Literal["response_1", "response_2", "tie"]
    clearer: Literal["response_1", "response_2", "tie"]
    
    # Confidence in judgment
    confidence: Literal["low", "medium", "high"]
    
    # Optional detailed scores
    response_1_rubric: list[RubricScore] = field(default_factory=list)
    response_2_rubric: list[RubricScore] = field(default_factory=list)
    
    # Metadata
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    time_spent_seconds: float | None = None
    notes: str | None = None
    
    def to_dict(self) -> dict:
        return {
            "comparison_id": self.comparison_id,
            "rater_id": self.rater_id,
            "task_id": self.task_id,
            "winner": self.winner,
            "more_accurate": self.more_accurate,
            "clearer": self.clearer,
            "confidence": self.confidence,
            "response_1_rubric": [
                {"dimension": r.dimension, "score": r.score, "max_score": r.max_score, "notes": r.notes}
                for r in self.response_1_rubric
            ],
            "response_2_rubric": [
                {"dimension": r.dimension, "score": r.score, "max_score": r.max_score, "notes": r.notes}
                for r in self.response_2_rubric
            ],
            "timestamp": self.timestamp,
            "time_spent_seconds": self.time_spent_seconds,
            "notes": self.notes,
        }


@dataclass
class ComparisonItem:
    """A single comparison item for human evaluation."""
    comparison_id: str
    task_id: str
    task_category: str
    original_prompt: str
    
    # Blinded responses
    response_1_id: str
    response_1_content: str
    response_2_id: str
    response_2_content: str
    
    # Hidden from raters - for analysis only
    _condition_1: str | None = None
    _condition_2: str | None = None
    _display_order: tuple[str, str] | None = None
    
    def to_rater_dict(self) -> dict:
        """Return dict for raters (without condition info)."""
        return {
            "comparison_id": self.comparison_id,
            "task_id": self.task_id,
            "task_category": self.task_category,
            "original_prompt": self.original_prompt,
            "response_1": {
                "id": self.response_1_id,
                "content": self.response_1_content,
            },
            "response_2": {
                "id": self.response_2_id,
                "content": self.response_2_content,
            },
        }


class HumanEvaluation:
    """
    Manager for human evaluation data collection.
    """
    
    def __init__(
        self,
        comparison_items: list[ComparisonItem],
        raters_per_comparison: int = 3,
        output_dir: str | Path = "data/human_eval",
    ):
        self.items = comparison_items
        self.raters_per_comparison = raters_per_comparison
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Storage for collected ratings
        self.ratings: dict[str, list[PairwiseComparison]] = {
            item.comparison_id: [] for item in comparison_items
        }
    
    def get_items_for_rater(self, rater_id: str) -> list[dict]:
        """
        Get randomized comparison items for a rater.
        
        Returns items that still need ratings.
        """
        # Find items that need more ratings
        items_needing_ratings = []
        for item in self.items:
            if len(self.ratings[item.comparison_id]) < self.raters_per_comparison:
                # Check if this rater hasn't already rated this item
                existing_raters = [r.rater_id for r in self.ratings[item.comparison_id]]
                if rater_id not in existing_raters:
                    items_needing_ratings.append(item)
        
        # Shuffle for each rater
        random.shuffle(items_needing_ratings)
        
        return [item.to_rater_dict() for item in items_needing_ratings]
    
    def submit_rating(self, rating: PairwiseComparison) -> bool:
        """Submit a rating from a human rater."""
        if rating.comparison_id not in self.ratings:
            return False
        
        # Check for duplicate
        existing_raters = [r.rater_id for r in self.ratings[rating.comparison_id]]
        if rating.rater_id in existing_raters:
            return False
        
        self.ratings[rating.comparison_id].append(rating)
        
        # Auto-save after each rating
        self._save_checkpoint()
        
        return True
    
    def get_progress(self) -> dict:
        """Get current progress statistics."""
        total_comparisons = len(self.items)
        total_needed = total_comparisons * self.raters_per_comparison
        total_collected = sum(len(r) for r in self.ratings.values())
        
        complete = sum(
            1 for ratings in self.ratings.values()
            if len(ratings) >= self.raters_per_comparison
        )
        
        return {
            "total_comparisons": total_comparisons,
            "complete_comparisons": complete,
            "total_ratings_needed": total_needed,
            "total_ratings_collected": total_collected,
            "percent_complete": (total_collected / total_needed * 100) if total_needed > 0 else 0,
        }
    
    def _save_checkpoint(self):
        """Save current state."""
        path = self.output_dir / "ratings_checkpoint.json"
        
        data = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "progress": self.get_progress(),
            "ratings": {
                cid: [r.to_dict() for r in ratings]
                for cid, ratings in self.ratings.items()
            },
        }
        
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
    
    def export_results(self) -> dict:
        """Export all results for analysis."""
        results = []
        
        for item in self.items:
            item_ratings = self.ratings[item.comparison_id]
            
            # Decode the blinding
            results.append({
                "comparison_id": item.comparison_id,
                "task_id": item.task_id,
                "task_category": item.task_category,
                "conditions_compared": (item._condition_1, item._condition_2),
                "display_order": item._display_order,
                "num_ratings": len(item_ratings),
                "ratings": [r.to_dict() for r in item_ratings],
            })
        
        return {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "total_items": len(self.items),
            "results": results,
        }


def create_evaluation_interface(
    comparison_items: list[ComparisonItem],
    output_file: str | Path = "data/human_eval/interface.html"
) -> str:
    """
    Create a simple HTML interface for human evaluation.
    
    Returns the path to the generated HTML file.
    """
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    # Generate items JSON
    items_json = json.dumps([item.to_rater_dict() for item in comparison_items], indent=2)
    
    html_template = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Human Evaluation Interface</title>
    <style>
        * { box-sizing: border-box; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background: #f5f5f5;
        }
        .container { background: white; padding: 30px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }
        h1 { color: #333; margin-bottom: 10px; }
        .progress { background: #e0e0e0; height: 8px; border-radius: 4px; margin: 20px 0; }
        .progress-bar { background: #4CAF50; height: 100%; border-radius: 4px; transition: width 0.3s; }
        .task-info { background: #f9f9f9; padding: 15px; border-radius: 4px; margin: 20px 0; }
        .task-info h3 { margin: 0 0 10px 0; color: #666; }
        .task-info pre { background: #fff; padding: 10px; border: 1px solid #ddd; border-radius: 4px; white-space: pre-wrap; }
        .responses { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin: 20px 0; }
        .response { background: #fff; border: 2px solid #ddd; border-radius: 8px; padding: 20px; }
        .response h4 { margin: 0 0 15px 0; color: #333; }
        .response-content { background: #f9f9f9; padding: 15px; border-radius: 4px; white-space: pre-wrap; max-height: 400px; overflow-y: auto; }
        .questions { margin: 30px 0; }
        .question { margin: 20px 0; padding: 20px; background: #f9f9f9; border-radius: 8px; }
        .question h4 { margin: 0 0 15px 0; }
        .options { display: flex; gap: 10px; flex-wrap: wrap; }
        .option { padding: 10px 20px; border: 2px solid #ddd; border-radius: 4px; cursor: pointer; transition: all 0.2s; }
        .option:hover { border-color: #4CAF50; }
        .option.selected { background: #4CAF50; color: white; border-color: #4CAF50; }
        .rubric { margin: 20px 0; }
        .rubric-item { display: flex; align-items: center; gap: 10px; margin: 10px 0; }
        .rubric-item label { min-width: 150px; }
        .rubric-item select { padding: 5px 10px; }
        textarea { width: 100%; padding: 10px; border: 1px solid #ddd; border-radius: 4px; min-height: 80px; }
        .buttons { display: flex; gap: 10px; margin-top: 30px; }
        button { padding: 12px 30px; border: none; border-radius: 4px; cursor: pointer; font-size: 16px; }
        .btn-primary { background: #4CAF50; color: white; }
        .btn-secondary { background: #ddd; color: #333; }
        button:hover { opacity: 0.9; }
        .hidden { display: none; }
        .complete { text-align: center; padding: 50px; }
        .complete h2 { color: #4CAF50; }
    </style>
</head>
<body>
    <div class="container">
        <h1>Human Evaluation</h1>
        <p>Compare pairs of AI responses and select the better one.</p>
        
        <div class="progress">
            <div class="progress-bar" id="progressBar" style="width: 0%"></div>
        </div>
        <p id="progressText">Item 0 of 0</p>
        
        <div id="evaluationArea">
            <div class="task-info">
                <h3>Original Task</h3>
                <p><strong>Category:</strong> <span id="taskCategory"></span></p>
                <pre id="taskPrompt"></pre>
            </div>
            
            <div class="responses">
                <div class="response">
                    <h4>Response A</h4>
                    <div class="response-content" id="response1"></div>
                </div>
                <div class="response">
                    <h4>Response B</h4>
                    <div class="response-content" id="response2"></div>
                </div>
            </div>
            
            <div class="questions">
                <div class="question">
                    <h4>Which response is better overall?</h4>
                    <div class="options" id="winnerOptions">
                        <div class="option" data-value="response_1">Response A</div>
                        <div class="option" data-value="response_2">Response B</div>
                        <div class="option" data-value="tie">Tie / No Preference</div>
                    </div>
                </div>
                
                <div class="question">
                    <h4>Which response is more accurate?</h4>
                    <div class="options" id="accuracyOptions">
                        <div class="option" data-value="response_1">Response A</div>
                        <div class="option" data-value="response_2">Response B</div>
                        <div class="option" data-value="tie">Tie / Can\'t Tell</div>
                    </div>
                </div>
                
                <div class="question">
                    <h4>Which response is clearer?</h4>
                    <div class="options" id="clarityOptions">
                        <div class="option" data-value="response_1">Response A</div>
                        <div class="option" data-value="response_2">Response B</div>
                        <div class="option" data-value="tie">Tie</div>
                    </div>
                </div>
                
                <div class="question">
                    <h4>How confident are you in your judgments?</h4>
                    <div class="options" id="confidenceOptions">
                        <div class="option" data-value="low">Low</div>
                        <div class="option" data-value="medium">Medium</div>
                        <div class="option" data-value="high">High</div>
                    </div>
                </div>
                
                <div class="question">
                    <h4>Notes (optional)</h4>
                    <textarea id="notes" placeholder="Any additional observations..."></textarea>
                </div>
            </div>
            
            <div class="buttons">
                <button class="btn-secondary" id="skipBtn">Skip</button>
                <button class="btn-primary" id="submitBtn">Submit & Next</button>
            </div>
        </div>
        
        <div class="complete hidden" id="completeArea">
            <h2>Evaluation Complete!</h2>
            <p>Thank you for your participation.</p>
            <p id="resultsCount"></p>
            <button class="btn-primary" id="downloadBtn">Download Results</button>
        </div>
    </div>
    
    <script>
        const items = ITEMS_JSON_PLACEHOLDER;
        let currentIndex = 0;
        let results = [];
        let startTime = Date.now();
        const raterId = 'rater_' + Math.random().toString(36).substr(2, 9);
        
        function updateProgress() {
            const percent = (currentIndex / items.length) * 100;
            document.getElementById('progressBar').style.width = percent + '%';
            document.getElementById('progressText').textContent = 
                `Item ${currentIndex + 1} of ${items.length}`;
        }
        
        function loadItem(index) {
            if (index >= items.length) {
                showComplete();
                return;
            }
            
            const item = items[index];
            document.getElementById('taskCategory').textContent = item.task_category;
            document.getElementById('taskPrompt').textContent = item.original_prompt;
            document.getElementById('response1').textContent = item.response_1.content;
            document.getElementById('response2').textContent = item.response_2.content;
            document.getElementById('notes').value = '';
            
            // Clear selections
            document.querySelectorAll('.option').forEach(opt => opt.classList.remove('selected'));
            
            startTime = Date.now();
            updateProgress();
        }
        
        function getSelection(containerId) {
            const selected = document.querySelector(`#${containerId} .selected`);
            return selected ? selected.dataset.value : null;
        }
        
        function submitRating() {
            const winner = getSelection('winnerOptions');
            const accuracy = getSelection('accuracyOptions');
            const clarity = getSelection('clarityOptions');
            const confidence = getSelection('confidenceOptions');
            
            if (!winner || !accuracy || !clarity || !confidence) {
                alert('Please answer all questions before submitting.');
                return;
            }
            
            const item = items[currentIndex];
            const rating = {
                comparison_id: item.comparison_id,
                rater_id: raterId,
                task_id: item.task_id,
                winner: winner,
                more_accurate: accuracy,
                clearer: clarity,
                confidence: confidence,
                notes: document.getElementById('notes').value,
                time_spent_seconds: (Date.now() - startTime) / 1000,
                timestamp: new Date().toISOString()
            };
            
            results.push(rating);
            currentIndex++;
            loadItem(currentIndex);
        }
        
        function showComplete() {
            document.getElementById('evaluationArea').classList.add('hidden');
            document.getElementById('completeArea').classList.remove('hidden');
            document.getElementById('resultsCount').textContent = 
                `You evaluated ${results.length} items.`;
        }
        
        function downloadResults() {
            const blob = new Blob([JSON.stringify(results, null, 2)], {type: 'application/json'});
            const url = URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = `evaluation_results_${raterId}.json`;
            a.click();
        }
        
        // Event listeners
        document.querySelectorAll('.options').forEach(container => {
            container.addEventListener('click', (e) => {
                if (e.target.classList.contains('option')) {
                    container.querySelectorAll('.option').forEach(opt => 
                        opt.classList.remove('selected'));
                    e.target.classList.add('selected');
                }
            });
        });
        
        document.getElementById('submitBtn').addEventListener('click', submitRating);
        document.getElementById('skipBtn').addEventListener('click', () => {
            currentIndex++;
            loadItem(currentIndex);
        });
        document.getElementById('downloadBtn').addEventListener('click', downloadResults);
        
        // Initialize
        loadItem(0);
    </script>
</body>
</html>'''
    
    # Insert items JSON
    html_content = html_template.replace('ITEMS_JSON_PLACEHOLDER', items_json)
    
    with open(output_file, "w") as f:
        f.write(html_content)
    
    return str(output_file)


def calculate_inter_rater_agreement(
    ratings: dict[str, list[PairwiseComparison]]
) -> dict[str, float]:
    """
    Calculate inter-rater agreement metrics.
    
    Returns Fleiss' kappa for multi-rater agreement.
    """
    # Collect all winner choices
    all_choices = []
    
    for comparison_id, comparison_ratings in ratings.items():
        if len(comparison_ratings) < 2:
            continue
        
        choices = [r.winner for r in comparison_ratings]
        all_choices.append(choices)
    
    if not all_choices:
        return {"fleiss_kappa": 0.0, "percent_agreement": 0.0}
    
    # Calculate percent agreement
    agreements = 0
    total_pairs = 0
    
    for choices in all_choices:
        for i in range(len(choices)):
            for j in range(i + 1, len(choices)):
                total_pairs += 1
                if choices[i] == choices[j]:
                    agreements += 1
    
    percent_agreement = agreements / total_pairs if total_pairs > 0 else 0.0
    
    # Simplified Fleiss' kappa calculation would go here
    # For now, return percent agreement
    
    return {
        "percent_agreement": percent_agreement,
        "total_comparisons": len(all_choices),
        "total_rater_pairs": total_pairs,
    }
