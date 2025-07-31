"""Solver implementation for AZR task solving."""

from typing import Tuple, List, Dict, Any
import time

from ..models import BaseModel
from ..tasks import BaseTask
from ..utils import get_logger

logger = get_logger(__name__)


class Solver:
    """Solver component that attempts to solve reasoning tasks."""

    def __init__(self, model: BaseModel, config: Dict[str, Any]):
        self.model = model
        self.config = config
        self.performance_history = []

    def solve_task(self, task: BaseTask) -> Tuple[str, bool]:
        """
        Attempt to solve a given task.

        Args:
            task: Task to solve

        Returns:
            Tuple of (solution_text, is_correct)
        """
        start_time = time.time()
        
        try:
            # Generate solution using the model
            prompt = task.generate_prompt()
            solution = self.model.generate(
                prompt,
                max_new_tokens=self.config.get("max_tokens", 512),
                temperature=self.config.get("temperature", 0.7),
                top_p=self.config.get("top_p", 0.9),
            )[0]
            
            # Validate solution
            result = task.validate_solution(solution)
            is_correct = result.success
            
            # Record performance
            solve_time = time.time() - start_time
            self.performance_history.append({
                "task_id": task.task_id,
                "task_type": task.task_type.value,
                "difficulty": task.metadata.difficulty.value,
                "is_correct": is_correct,
                "solve_time": solve_time,
            })
            
            logger.debug(f"Solved task {task.task_id}: {'✓' if is_correct else '✗'}")
            return solution, is_correct
            
        except Exception as e:
            logger.error(f"Error solving task {task.task_id}: {str(e)}")
            return f"Error: {str(e)}", False

    def get_performance_history(self) -> List[Dict[str, Any]]:
        """Get history of solver performance."""
        return self.performance_history.copy()

    def get_recent_performance(self, window: int = 10) -> float:
        """Get recent success rate."""
        if not self.performance_history:
            return 0.0
        
        recent = self.performance_history[-window:]
        correct = sum(1 for p in recent if p["is_correct"])
        return correct / len(recent)