"""
Base classes for task definitions.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any
import uuid
import json
from pathlib import Path


@dataclass
class ScoringRubric:
    """Rubric for scoring a task response."""
    dimensions: dict[str, str]  # dimension_name -> description
    scale_min: int = 0
    scale_max: int = 5
    weights: dict[str, float] | None = None  # Optional weights per dimension
    
    def get_weight(self, dimension: str) -> float:
        if self.weights is None:
            return 1.0
        return self.weights.get(dimension, 1.0)


@dataclass
class Task:
    """A single experimental task."""
    id: str
    category: str
    prompt: str  # The base question/instruction
    ground_truth: Any | None = None  # Reference answer, test cases, etc.
    rubric: ScoringRubric | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    
    @classmethod
    def create(
        cls,
        category: str,
        prompt: str,
        ground_truth: Any = None,
        rubric: ScoringRubric | None = None,
        **metadata
    ) -> "Task":
        """Create a new task with auto-generated ID."""
        return cls(
            id=f"{category}_{uuid.uuid4().hex[:8]}",
            category=category,
            prompt=prompt,
            ground_truth=ground_truth,
            rubric=rubric,
            metadata=metadata,
        )
    
    def to_dict(self) -> dict:
        """Serialize to dictionary."""
        return {
            "id": self.id,
            "category": self.category,
            "prompt": self.prompt,
            "ground_truth": self.ground_truth,
            "rubric": {
                "dimensions": self.rubric.dimensions,
                "scale_min": self.rubric.scale_min,
                "scale_max": self.rubric.scale_max,
                "weights": self.rubric.weights,
            } if self.rubric else None,
            "metadata": self.metadata,
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> "Task":
        """Deserialize from dictionary."""
        rubric = None
        if data.get("rubric"):
            rubric = ScoringRubric(**data["rubric"])
        return cls(
            id=data["id"],
            category=data["category"],
            prompt=data["prompt"],
            ground_truth=data.get("ground_truth"),
            rubric=rubric,
            metadata=data.get("metadata", {}),
        )


class TaskCategory(ABC):
    """Base class for a category of tasks."""
    
    name: str
    description: str
    
    def __init__(self, n_tasks: int = 40):
        self.n_tasks = n_tasks
        self._tasks: list[Task] | None = None
    
    @abstractmethod
    def generate_tasks(self) -> list[Task]:
        """Generate all tasks for this category."""
        pass
    
    @abstractmethod
    def get_default_rubric(self) -> ScoringRubric:
        """Get the default scoring rubric for this category."""
        pass
    
    @property
    def tasks(self) -> list[Task]:
        """Get tasks, generating if needed."""
        if self._tasks is None:
            self._tasks = self.generate_tasks()
        return self._tasks
    
    def __len__(self) -> int:
        return len(self.tasks)
    
    def __iter__(self):
        return iter(self.tasks)


class TaskSuite:
    """Collection of all task categories."""
    
    def __init__(self):
        self.categories: dict[str, TaskCategory] = {}
    
    def add_category(self, category: TaskCategory):
        """Add a task category."""
        self.categories[category.name] = category
    
    def get_all_tasks(self) -> list[Task]:
        """Get all tasks from all categories."""
        tasks = []
        for category in self.categories.values():
            tasks.extend(category.tasks)
        return tasks
    
    def get_tasks_by_category(self, category_name: str) -> list[Task]:
        """Get tasks for a specific category."""
        if category_name not in self.categories:
            raise ValueError(f"Unknown category: {category_name}")
        return self.categories[category_name].tasks
    
    def save(self, path: str | Path):
        """Save task suite to JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        data = {
            "categories": list(self.categories.keys()),
            "tasks": [t.to_dict() for t in self.get_all_tasks()],
        }
        
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
    
    @classmethod
    def load(cls, path: str | Path) -> "TaskSuite":
        """Load task suite from JSON file."""
        with open(path) as f:
            data = json.load(f)
        
        suite = cls()
        # Note: This loads tasks but not the category objects
        # For full reconstruction, need to regenerate categories
        return suite
    
    def __len__(self) -> int:
        return sum(len(c) for c in self.categories.values())
    
    def summary(self) -> str:
        """Get a summary of the task suite."""
        lines = ["Task Suite Summary", "=" * 40]
        for name, cat in self.categories.items():
            lines.append(f"  {name}: {len(cat)} tasks")
        lines.append(f"  Total: {len(self)} tasks")
        return "\n".join(lines)
