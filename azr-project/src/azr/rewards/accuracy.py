"""Accuracy reward implementation for AZR solver."""

from typing import Dict, Any, Optional
import numpy as np

from ..utils import get_logger

logger = get_logger(__name__)


class AccuracyReward:
    """
    Accuracy reward for the solver based on correctness and solution quality.
    
    The reward encourages the solver to provide correct and well-reasoned solutions.
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.correctness_weight = config.get("correctness_weight", 0.7)
        self.reasoning_weight = config.get("reasoning_weight", 0.2)
        self.efficiency_weight = config.get("efficiency_weight", 0.1)

    def compute_reward(
        self,
        is_correct: bool,
        solution: str = "",
        solve_time: Optional[float] = None,
        task_complexity: float = 0.5,
    ) -> float:
        """
        Compute accuracy reward for a solver solution.

        Args:
            is_correct: Whether the solution is correct
            solution: The solution text (for quality assessment)
            solve_time: Time taken to solve (for efficiency assessment)
            task_complexity: Complexity of the task (0-1 scale)

        Returns:
            Accuracy reward (0-1 scale)
        """
        # Component 1: Correctness Reward
        correctness_reward = 1.0 if is_correct else 0.0

        # Component 2: Reasoning Quality Reward
        reasoning_reward = self._compute_reasoning_reward(solution, is_correct)

        # Component 3: Efficiency Reward
        efficiency_reward = self._compute_efficiency_reward(
            solve_time, task_complexity, is_correct
        )

        # Combine components
        total_reward = (
            self.correctness_weight * correctness_reward
            + self.reasoning_weight * reasoning_reward
            + self.efficiency_weight * efficiency_reward
        )

        return np.clip(total_reward, 0.0, 1.0)

    def _compute_reasoning_reward(self, solution: str, is_correct: bool) -> float:
        """
        Assess the quality of reasoning in the solution.
        
        Higher reward for solutions that:
        - Show clear step-by-step thinking
        - Explain the approach
        - Demonstrate understanding of the problem
        """
        if not solution:
            return 0.0

        reasoning_score = 0.0
        solution_lower = solution.lower()

        # Look for reasoning indicators
        reasoning_indicators = [
            "step", "first", "then", "next", "finally", "because", "since",
            "therefore", "thus", "so", "analysis", "approach", "strategy",
            "trace", "consider", "think", "reasoning", "logic"
        ]

        # Count reasoning indicators
        indicator_count = sum(1 for indicator in reasoning_indicators 
                            if indicator in solution_lower)
        
        # Normalize by solution length to avoid reward hacking
        solution_words = len(solution.split())
        if solution_words > 0:
            reasoning_density = min(indicator_count / max(solution_words / 10, 1), 1.0)
            reasoning_score += reasoning_density * 0.4

        # Look for structured presentation
        structure_indicators = [
            "1.", "2.", "3.", "step 1", "step 2", "firstly", "secondly",
            "output:", "answer:", "result:", "solution:"
        ]
        
        structure_count = sum(1 for indicator in structure_indicators 
                            if indicator in solution_lower)
        if structure_count > 0:
            reasoning_score += 0.3

        # Bonus for showing work (even if incorrect)
        if any(indicator in solution_lower for indicator in 
               ["calculate", "compute", "evaluate", "substitute", "apply"]):
            reasoning_score += 0.2

        # If correct, full reasoning bonus; if incorrect, partial credit
        if is_correct:
            return min(reasoning_score, 1.0)
        else:
            # Give partial credit for good reasoning even if wrong
            return min(reasoning_score * 0.6, 0.6)

    def _compute_efficiency_reward(
        self,
        solve_time: Optional[float],
        task_complexity: float,
        is_correct: bool,
    ) -> float:
        """
        Assess efficiency of the solution.
        
        Higher reward for solutions that:
        - Are solved quickly relative to task complexity
        - Don't take excessive time
        - Balance speed with accuracy
        """
        if solve_time is None or not is_correct:
            # No efficiency reward if no timing info or incorrect
            return 0.5 if is_correct else 0.0

        # Expected solve time based on complexity (rough heuristic)
        expected_time = 10 + task_complexity * 30  # 10-40 seconds range

        # Efficiency score based on how close to expected time
        if solve_time <= expected_time:
            # Faster than expected is good
            efficiency_score = 1.0
        elif solve_time <= expected_time * 2:
            # Reasonably close to expected
            efficiency_score = 0.8
        elif solve_time <= expected_time * 3:
            # Somewhat slow
            efficiency_score = 0.6
        else:
            # Very slow
            efficiency_score = 0.3

        # Bonus for very fast correct solutions
        if solve_time <= expected_time * 0.5:
            efficiency_score = min(efficiency_score * 1.2, 1.0)

        return efficiency_score

    def compute_partial_credit(
        self,
        solution: str,
        expected_approach: Optional[str] = None,
        partial_correctness: float = 0.0,
    ) -> float:
        """
        Compute partial credit for incorrect but partially useful solutions.

        Args:
            solution: The solution text
            expected_approach: Description of expected approach (optional)
            partial_correctness: How close the solution was (0-1)

        Returns:
            Partial credit reward (0-1 scale)
        """
        base_partial = partial_correctness * 0.5  # Max 50% for partial correctness

        # Add credit for good reasoning process
        reasoning_quality = self._compute_reasoning_reward(solution, is_correct=False)
        reasoning_credit = reasoning_quality * 0.3  # Max 30% for reasoning

        # Add credit for attempting the right approach
        approach_credit = 0.0
        if expected_approach and solution:
            approach_keywords = expected_approach.lower().split()
            solution_lower = solution.lower()
            
            keyword_matches = sum(1 for keyword in approach_keywords 
                                if keyword in solution_lower and len(keyword) > 3)
            
            if len(approach_keywords) > 0:
                approach_credit = (keyword_matches / len(approach_keywords)) * 0.2

        total_partial = base_partial + reasoning_credit + approach_credit
        return np.clip(total_partial, 0.0, 0.8)  # Cap at 80% for incorrect solutions

    def get_reward_breakdown(
        self,
        is_correct: bool,
        solution: str = "",
        solve_time: Optional[float] = None,
        task_complexity: float = 0.5,
    ) -> Dict[str, float]:
        """
        Get detailed breakdown of reward components for analysis.

        Returns:
            Dictionary with reward component breakdown
        """
        correctness_reward = 1.0 if is_correct else 0.0
        reasoning_reward = self._compute_reasoning_reward(solution, is_correct)
        efficiency_reward = self._compute_efficiency_reward(solve_time, task_complexity, is_correct)

        total_reward = (
            self.correctness_weight * correctness_reward
            + self.reasoning_weight * reasoning_reward
            + self.efficiency_weight * efficiency_reward
        )

        return {
            "correctness_reward": correctness_reward,
            "reasoning_reward": reasoning_reward,
            "efficiency_reward": efficiency_reward,
            "total_reward": np.clip(total_reward, 0.0, 1.0),
            "weights": {
                "correctness": self.correctness_weight,
                "reasoning": self.reasoning_weight,
                "efficiency": self.efficiency_weight,
            },
            "metadata": {
                "solve_time": solve_time,
                "task_complexity": task_complexity,
                "solution_length": len(solution.split()) if solution else 0,
            },
        }