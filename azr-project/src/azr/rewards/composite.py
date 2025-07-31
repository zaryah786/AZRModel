"""Composite reward system combining multiple reward types."""

from typing import Dict, Any, List, Optional

from .learnability import LearnabilityReward
from .accuracy import AccuracyReward
from ..tasks import BaseTask
from ..utils import get_logger

logger = get_logger(__name__)


class CompositeReward:
    """
    Composite reward system that combines learnability and accuracy rewards.
    
    This system provides rewards for both the proposer (learnability-based)
    and solver (accuracy-based) components of the AZR system.
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        
        # Initialize component reward systems
        self.learnability_reward = LearnabilityReward(
            config.get("learnability", {})
        )
        self.accuracy_reward = AccuracyReward(
            config.get("accuracy", {})
        )
        
        # Global reward weights
        self.learnability_weight = config.get("learnability_weight", 1.0)
        self.accuracy_weight = config.get("accuracy_weight", 1.0)

    def compute_learnability_reward(
        self,
        task: BaseTask,
        solution: str,
        solver_correct: bool,
        performance_history: List[Dict[str, Any]],
    ) -> float:
        """
        Compute learnability reward for the proposer.

        Args:
            task: The proposed task
            solution: Solver's solution attempt
            solver_correct: Whether solver got it correct
            performance_history: Recent solver performance history

        Returns:
            Learnability reward (0-1 scale)
        """
        base_reward = self.learnability_reward.compute_reward(
            task, solution, solver_correct, performance_history
        )
        
        return base_reward * self.learnability_weight

    def compute_learnability_with_rollouts(
        self,
        task: BaseTask,
        solver_model,
        num_rollouts: int = 8
    ) -> float:
        """
        Compute learnability reward using rollouts (AZR's core method).

        Args:
            task: The proposed task
            solver_model: The solver model
            num_rollouts: Number of rollouts to perform

        Returns:
            Learnability reward based on moderate difficulty
        """
        base_reward = self.learnability_reward.compute_learnability_with_rollouts(
            task, solver_model, num_rollouts
        )
        
        return base_reward * self.learnability_weight

    def compute_accuracy_reward(
        self,
        is_correct: bool,
        solution: str = "",
        solve_time: Optional[float] = None,
        task_complexity: float = 0.5,
    ) -> float:
        """
        Compute accuracy reward for the solver.

        Args:
            is_correct: Whether the solution is correct
            solution: The solution text
            solve_time: Time taken to solve
            task_complexity: Complexity of the task

        Returns:
            Accuracy reward (0-1 scale)
        """
        base_reward = self.accuracy_reward.compute_reward(
            is_correct, solution, solve_time, task_complexity
        )
        
        return base_reward * self.accuracy_weight

    def compute_combined_reward(
        self,
        task: BaseTask,
        solution: str,
        solver_correct: bool,
        performance_history: List[Dict[str, Any]],
        solve_time: Optional[float] = None,
    ) -> Dict[str, float]:
        """
        Compute both learnability and accuracy rewards.

        Args:
            task: The task
            solution: Solver's solution
            solver_correct: Whether solver was correct
            performance_history: Performance history
            solve_time: Time taken to solve

        Returns:
            Dictionary with both reward types
        """
        learnability_reward = self.compute_learnability_reward(
            task, solution, solver_correct, performance_history
        )
        
        accuracy_reward = self.compute_accuracy_reward(
            solver_correct, solution, solve_time, task.get_complexity_score()
        )
        
        return {
            "learnability_reward": learnability_reward,
            "accuracy_reward": accuracy_reward,
            "total_reward": learnability_reward + accuracy_reward,
        }

    def get_detailed_breakdown(
        self,
        task: BaseTask,
        solution: str,
        solver_correct: bool,
        performance_history: List[Dict[str, Any]],
        solve_time: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Get detailed breakdown of all reward components.

        Returns:
            Comprehensive dictionary with all reward breakdowns
        """
        # Get learnability breakdown
        learnability_breakdown = self.learnability_reward.get_reward_breakdown(
            task, solution, solver_correct, performance_history
        )
        
        # Get accuracy breakdown
        accuracy_breakdown = self.accuracy_reward.get_reward_breakdown(
            solver_correct, solution, solve_time, task.get_complexity_score()
        )
        
        # Combine into comprehensive breakdown
        return {
            "task_info": {
                "task_id": task.task_id,
                "task_type": task.task_type.value,
                "difficulty": task.metadata.difficulty.value,
                "complexity": task.get_complexity_score(),
            },
            "solution_info": {
                "is_correct": solver_correct,
                "solve_time": solve_time,
                "solution_length": len(solution.split()) if solution else 0,
            },
            "learnability": {
                **learnability_breakdown,
                "weighted_total": learnability_breakdown["total_reward"] * self.learnability_weight,
            },
            "accuracy": {
                **accuracy_breakdown,
                "weighted_total": accuracy_breakdown["total_reward"] * self.accuracy_weight,
            },
            "composite": {
                "learnability_weight": self.learnability_weight,
                "accuracy_weight": self.accuracy_weight,
                "final_learnability_reward": learnability_breakdown["total_reward"] * self.learnability_weight,
                "final_accuracy_reward": accuracy_breakdown["total_reward"] * self.accuracy_weight,
                "total_composite_reward": (
                    learnability_breakdown["total_reward"] * self.learnability_weight +
                    accuracy_breakdown["total_reward"] * self.accuracy_weight
                ),
            },
        }

    def update_weights(self, learnability_weight: float, accuracy_weight: float):
        """
        Update the global reward weights.

        Args:
            learnability_weight: Weight for learnability rewards
            accuracy_weight: Weight for accuracy rewards
        """
        self.learnability_weight = learnability_weight
        self.accuracy_weight = accuracy_weight
        
        logger.info(f"Updated reward weights: learnability={learnability_weight}, accuracy={accuracy_weight}")

    def get_reward_statistics(
        self,
        reward_history: List[Dict[str, float]]
    ) -> Dict[str, Any]:
        """
        Compute statistics over a history of rewards.

        Args:
            reward_history: List of reward dictionaries

        Returns:
            Statistics about reward distribution
        """
        if not reward_history:
            return {"error": "No reward history provided"}

        # Extract reward values
        learnability_rewards = [r.get("learnability_reward", 0) for r in reward_history]
        accuracy_rewards = [r.get("accuracy_reward", 0) for r in reward_history]
        total_rewards = [r.get("total_reward", 0) for r in reward_history]

        def compute_stats(values):
            if not values:
                return {"mean": 0, "std": 0, "min": 0, "max": 0}
            
            import numpy as np
            return {
                "mean": np.mean(values),
                "std": np.std(values),
                "min": np.min(values),
                "max": np.max(values),
                "median": np.median(values),
            }

        return {
            "sample_count": len(reward_history),
            "learnability_stats": compute_stats(learnability_rewards),
            "accuracy_stats": compute_stats(accuracy_rewards),
            "total_stats": compute_stats(total_rewards),
            "reward_balance": {
                "learnability_contribution": (
                    sum(learnability_rewards) / max(sum(total_rewards), 1e-8)
                ),
                "accuracy_contribution": (
                    sum(accuracy_rewards) / max(sum(total_rewards), 1e-8)
                ),
            },
        }

    def adaptive_weight_update(
        self,
        reward_history: List[Dict[str, float]],
        target_balance: float = 0.5,
    ):
        """
        Adaptively update weights based on reward history to maintain balance.

        Args:
            reward_history: Recent reward history
            target_balance: Target balance for learnability rewards (0-1)
        """
        if len(reward_history) < 10:
            return  # Need sufficient history

        stats = self.get_reward_statistics(reward_history)
        current_balance = stats["reward_balance"]["learnability_contribution"]

        # Adjust weights to move toward target balance
        adjustment_rate = 0.1  # Conservative adjustment
        
        if current_balance < target_balance:
            # Increase learnability weight, decrease accuracy weight
            self.learnability_weight += adjustment_rate
            self.accuracy_weight = max(0.1, self.accuracy_weight - adjustment_rate)
        elif current_balance > target_balance:
            # Decrease learnability weight, increase accuracy weight
            self.learnability_weight = max(0.1, self.learnability_weight - adjustment_rate)
            self.accuracy_weight += adjustment_rate

        logger.info(
            f"Adaptive weight update: balance={current_balance:.3f} -> target={target_balance:.3f}, "
            f"weights: learnability={self.learnability_weight:.3f}, accuracy={self.accuracy_weight:.3f}"
        )