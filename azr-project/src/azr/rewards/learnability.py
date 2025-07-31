"""Learnability reward implementation for AZR proposer."""

from typing import Dict, Any, List
import numpy as np

from ..tasks import BaseTask
from ..utils import get_logger

logger = get_logger(__name__)


class LearnabilityReward:
    """
    Learnability reward for the proposer based on how much the solver learns from a task.
    
    The reward encourages the proposer to generate tasks that maximize the solver's learning progress.
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.learning_window = config.get("learning_window", 10)
        self.difficulty_weight = config.get("difficulty_weight", 0.3)
        self.novelty_weight = config.get("novelty_weight", 0.2)
        self.progress_weight = config.get("progress_weight", 0.5)

    def compute_reward(
        self,
        task: BaseTask,
        solution: str,
        solver_correct: bool,
        performance_history: List[Dict[str, Any]],
    ) -> float:
        """
        Compute learnability reward for a proposed task.

        Args:
            task: The proposed task
            solution: Solver's solution attempt
            solver_correct: Whether solver got it correct
            performance_history: Recent solver performance history

        Returns:
            Learnability reward (0-1 scale)
        """
        if not performance_history:
            # No history available, give neutral reward
            return 0.5

        # Component 1: Learning Progress Reward
        progress_reward = self._compute_progress_reward(
            task, solver_correct, performance_history
        )

        # Component 2: Difficulty Appropriateness Reward
        difficulty_reward = self._compute_difficulty_reward(
            task, solver_correct, performance_history
        )

        # Component 3: Novelty Reward
        novelty_reward = self._compute_novelty_reward(task, performance_history)

        # Combine components
        total_reward = (
            self.progress_weight * progress_reward
            + self.difficulty_weight * difficulty_reward
            + self.novelty_weight * novelty_reward
        )

        return np.clip(total_reward, 0.0, 1.0)

    def compute_learnability_with_rollouts(
        self,
        task: BaseTask,
        solver_model,
        num_rollouts: int = 8
    ) -> float:
        """
        Compute learnability reward using multiple solver rollouts.
        
        This is the core AZR learnability computation where we test the task
        multiple times to estimate its learning value.

        Args:
            task: The proposed task
            solver_model: The solver model to test with
            num_rollouts: Number of rollouts to perform

        Returns:
            Learnability reward based on moderate difficulty principle
        """
        if num_rollouts <= 0:
            return 0.5

        correct_count = 0
        
        # Run multiple rollouts
        for _ in range(num_rollouts):
            try:
                # Generate solution using solver
                prompt = task.generate_prompt()
                solution = solver_model.generate(
                    prompt,
                    max_new_tokens=512,
                    temperature=0.7,
                    do_sample=True
                )[0]
                
                # Validate solution
                result = task.validate_solution(solution)
                if result.success:
                    correct_count += 1
                    
            except Exception as e:
                logger.debug(f"Rollout failed: {str(e)}")
                continue

        # Calculate success rate
        success_rate = correct_count / num_rollouts
        
        # Apply moderate difficulty principle
        # Reward = 0 if too easy (100% success) or too hard (0% success)
        # Reward = 1 - success_rate for moderate difficulty
        if success_rate == 0.0 or success_rate == 1.0:
            return 0.0
        else:
            # Peak reward at 50% success rate
            return 1.0 - abs(success_rate - 0.5) * 2.0

    def _compute_progress_reward(
        self,
        task: BaseTask,
        solver_correct: bool,
        performance_history: List[Dict[str, Any]],
    ) -> float:
        """
        Reward based on whether the task promotes learning progress.
        
        High reward if:
        - Task is challenging but solvable (around 30-70% success rate zone)
        - Solver performance is improving on similar tasks
        """
        # Get recent performance on similar tasks
        similar_tasks = [
            p for p in performance_history[-self.learning_window:]
            if p.get("task_type") == task.task_type.value
            and p.get("difficulty") == task.metadata.difficulty.value
        ]

        if not similar_tasks:
            # No similar tasks, give moderate reward
            return 0.5

        # Compute recent success rate
        recent_success_rate = sum(p["is_correct"] for p in similar_tasks) / len(similar_tasks)

        # Optimal learning happens when success rate is 30-70%
        if 0.3 <= recent_success_rate <= 0.7:
            progress_reward = 1.0
        elif recent_success_rate < 0.3:
            # Too hard, but solver attempting shows promise
            progress_reward = 0.6 if not solver_correct else 0.8
        elif recent_success_rate > 0.7:
            # Too easy, but still some value if it builds confidence
            progress_reward = 0.4 if solver_correct else 0.2
        else:
            progress_reward = 0.5

        # Bonus if solver is showing improvement trend
        if len(similar_tasks) >= 3:
            recent_half = similar_tasks[-len(similar_tasks)//2:]
            earlier_half = similar_tasks[:len(similar_tasks)//2]
            
            recent_rate = sum(p["is_correct"] for p in recent_half) / len(recent_half)
            earlier_rate = sum(p["is_correct"] for p in earlier_half) / len(earlier_half)
            
            if recent_rate > earlier_rate:
                progress_reward *= 1.2  # 20% bonus for improvement
            elif recent_rate < earlier_rate:
                progress_reward *= 0.9  # 10% penalty for regression

        return np.clip(progress_reward, 0.0, 1.0)

    def _compute_difficulty_reward(
        self,
        task: BaseTask,
        solver_correct: bool,
        performance_history: List[Dict[str, Any]],
    ) -> float:
        """
        Reward based on difficulty appropriateness.
        
        Good difficulty means:
        - Not too easy (solver always succeeds)
        - Not too hard (solver never succeeds)
        - Matches solver's current capability level
        """
        # Get solver's overall recent performance
        recent_performance = performance_history[-self.learning_window:]
        overall_success_rate = sum(p["is_correct"] for p in recent_performance) / len(recent_performance)

        # Get task complexity score
        task_complexity = task.get_complexity_score()

        # Ideal difficulty should match solver capability
        # If solver is performing well (>70%), give harder tasks
        # If solver is struggling (<30%), give easier tasks
        if overall_success_rate > 0.7:
            # Solver is doing well, reward harder tasks
            if task_complexity > 0.6:
                difficulty_reward = 1.0
            elif task_complexity > 0.4:
                difficulty_reward = 0.7
            else:
                difficulty_reward = 0.3
        elif overall_success_rate < 0.3:
            # Solver is struggling, reward easier tasks
            if task_complexity < 0.4:
                difficulty_reward = 1.0
            elif task_complexity < 0.6:
                difficulty_reward = 0.7
            else:
                difficulty_reward = 0.2
        else:
            # Solver is in good learning zone, reward medium difficulty
            if 0.4 <= task_complexity <= 0.6:
                difficulty_reward = 1.0
            else:
                difficulty_reward = 0.6

        return difficulty_reward

    def _compute_novelty_reward(
        self,
        task: BaseTask,
        performance_history: List[Dict[str, Any]],
    ) -> float:
        """
        Reward based on task novelty and diversity.
        
        Higher reward for:
        - Task types that haven't been seen recently
        - Tasks with different characteristics than recent ones
        """
        recent_tasks = performance_history[-self.learning_window:]
        
        if not recent_tasks:
            return 1.0  # First task is maximally novel

        # Check task type diversity
        recent_task_types = [p.get("task_type") for p in recent_tasks]
        task_type_count = recent_task_types.count(task.task_type.value)
        type_frequency = task_type_count / len(recent_tasks)

        # Reward less frequent task types
        type_novelty = 1.0 - type_frequency

        # Check difficulty diversity
        recent_difficulties = [p.get("difficulty") for p in recent_tasks]
        difficulty_count = recent_difficulties.count(task.metadata.difficulty.value)
        difficulty_frequency = difficulty_count / len(recent_tasks)

        # Reward less frequent difficulties
        difficulty_novelty = 1.0 - difficulty_frequency

        # Combine novelty factors
        novelty_reward = (type_novelty + difficulty_novelty) / 2.0

        return novelty_reward

    def get_reward_breakdown(
        self,
        task: BaseTask,
        solution: str,
        solver_correct: bool,
        performance_history: List[Dict[str, Any]],
    ) -> Dict[str, float]:
        """
        Get detailed breakdown of reward components for analysis.

        Returns:
            Dictionary with reward component breakdown
        """
        if not performance_history:
            return {
                "progress_reward": 0.5,
                "difficulty_reward": 0.5,
                "novelty_reward": 0.5,
                "total_reward": 0.5,
            }

        progress_reward = self._compute_progress_reward(task, solver_correct, performance_history)
        difficulty_reward = self._compute_difficulty_reward(task, solver_correct, performance_history)
        novelty_reward = self._compute_novelty_reward(task, performance_history)

        total_reward = (
            self.progress_weight * progress_reward
            + self.difficulty_weight * difficulty_reward
            + self.novelty_weight * novelty_reward
        )

        return {
            "progress_reward": progress_reward,
            "difficulty_reward": difficulty_reward,
            "novelty_reward": novelty_reward,
            "total_reward": np.clip(total_reward, 0.0, 1.0),
            "weights": {
                "progress": self.progress_weight,
                "difficulty": self.difficulty_weight,
                "novelty": self.novelty_weight,
            },
        }