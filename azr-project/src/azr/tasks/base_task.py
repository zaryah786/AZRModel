"""Base task class for AZR reasoning tasks."""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List
from dataclasses import dataclass
from enum import Enum
import json


class TaskType(Enum):
    """Types of reasoning tasks in AZR."""
    DEDUCTION = "deduction"  # Given program + input → predict output
    ABDUCTION = "abduction"  # Given program + output → infer input
    INDUCTION = "induction"  # Given input/output pairs → synthesize program


class TaskDifficulty(Enum):
    """Difficulty levels for tasks."""
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


@dataclass
class TaskResult:
    """Result of task execution or solving."""
    success: bool
    output: Any
    error_message: Optional[str] = None
    execution_time: Optional[float] = None
    memory_usage: Optional[int] = None


@dataclass
class TaskMetadata:
    """Metadata for a task."""
    difficulty: TaskDifficulty
    estimated_solve_time: Optional[float] = None
    tags: Optional[List[str]] = None
    created_by: str = "proposer"
    educational_objective: Optional[str] = None


class BaseTask(ABC):
    """Abstract base class for all AZR reasoning tasks."""

    def __init__(
        self,
        task_id: str,
        task_type: TaskType,
        description: str,
        metadata: Optional[TaskMetadata] = None,
    ):
        """
        Initialize a base task.

        Args:
            task_id: Unique identifier for the task
            task_type: Type of reasoning task
            description: Human-readable description of the task
            metadata: Additional metadata about the task
        """
        self.task_id = task_id
        self.task_type = task_type
        self.description = description
        self.metadata = metadata or TaskMetadata(difficulty=TaskDifficulty.MEDIUM)

    @abstractmethod
    def generate_prompt(self) -> str:
        """Generate the prompt for this task."""
        pass

    @abstractmethod
    def validate_solution(self, solution: str) -> TaskResult:
        """
        Validate a proposed solution to this task.

        Args:
            solution: The proposed solution string

        Returns:
            TaskResult indicating success/failure and details
        """
        pass

    @abstractmethod
    def get_ground_truth(self) -> Any:
        """Get the ground truth answer for this task."""
        pass

    @abstractmethod
    def compute_reward(self, solution: str, solver_correct: bool) -> float:
        """
        Compute reward for this task.

        Args:
            solution: The attempted solution
            solver_correct: Whether the solver got it correct

        Returns:
            Reward value (typically between 0 and 1)
        """
        pass

    def to_dict(self) -> Dict[str, Any]:
        """Convert task to dictionary representation."""
        return {
            "task_id": self.task_id,
            "task_type": self.task_type.value,
            "description": self.description,
            "metadata": {
                "difficulty": self.metadata.difficulty.value,
                "estimated_solve_time": self.metadata.estimated_solve_time,
                "tags": self.metadata.tags,
                "created_by": self.metadata.created_by,
                "educational_objective": self.metadata.educational_objective,
            },
            "prompt": self.generate_prompt(),
            "ground_truth": self.get_ground_truth(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BaseTask":
        """Create task instance from dictionary representation."""
        raise NotImplementedError("Subclasses must implement from_dict method")

    def to_json(self) -> str:
        """Convert task to JSON string."""
        return json.dumps(self.to_dict(), indent=2)

    def get_complexity_score(self) -> float:
        """
        Estimate the complexity of this task.

        Returns:
            Complexity score between 0 and 1
        """
        # Base implementation - subclasses can override
        difficulty_scores = {
            TaskDifficulty.EASY: 0.2,
            TaskDifficulty.MEDIUM: 0.5,
            TaskDifficulty.HARD: 0.8,
        }
        return difficulty_scores.get(self.metadata.difficulty, 0.5)

    def is_deterministic(self) -> bool:
        """
        Check if this task has deterministic output.

        Returns:
            True if task output is deterministic
        """
        # Base implementation - most tasks should be deterministic
        return True

    def get_learning_objectives(self) -> List[str]:
        """
        Get the learning objectives this task addresses.

        Returns:
            List of learning objective strings
        """
        # Base implementation - subclasses should override
        return [f"{self.task_type.value}_reasoning"]

    def __str__(self) -> str:
        """String representation of the task."""
        return f"{self.task_type.value.title()}Task({self.task_id}): {self.description[:50]}..."

    def __repr__(self) -> str:
        """Detailed string representation of the task."""
        return (
            f"{self.__class__.__name__}("
            f"task_id='{self.task_id}', "
            f"task_type={self.task_type}, "
            f"difficulty={self.metadata.difficulty})"
        )