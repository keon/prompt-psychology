"""Task suite for the experiment."""

from .base import Task, TaskCategory, TaskSuite
from .factual_qa import FactualQATasks
from .math_reasoning import MathReasoningTasks
from .code_generation import CodeGenerationTasks
from .summarization import SummarizationTasks
from .professional_writing import ProfessionalWritingTasks

__all__ = [
    "Task",
    "TaskCategory", 
    "TaskSuite",
    "FactualQATasks",
    "MathReasoningTasks",
    "CodeGenerationTasks",
    "SummarizationTasks",
    "ProfessionalWritingTasks",
]


def load_all_tasks(tasks_per_category: int = 40) -> TaskSuite:
    """Load all tasks from all categories."""
    suite = TaskSuite()
    
    # Load each category
    suite.add_category(FactualQATasks(n_tasks=tasks_per_category))
    suite.add_category(MathReasoningTasks(n_tasks=tasks_per_category))
    suite.add_category(CodeGenerationTasks(n_tasks=tasks_per_category))
    suite.add_category(SummarizationTasks(n_tasks=tasks_per_category))
    suite.add_category(ProfessionalWritingTasks(n_tasks=tasks_per_category))
    
    return suite
