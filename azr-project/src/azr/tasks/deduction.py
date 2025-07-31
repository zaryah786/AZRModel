"""Deduction task implementation for AZR."""

from typing import Dict, Any, Optional, List
import re
import ast
import time
from dataclasses import dataclass

from .base_task import BaseTask, TaskType, TaskResult, TaskMetadata


@dataclass
class DeductionTaskData:
    """Data structure for deduction tasks."""
    program: str
    input_data: Any
    expected_output: Any
    function_name: str = "main"


class DeductionTask(BaseTask):
    """
    Deduction task: Given program + input → predict output.
    
    The solver must predict what output a given program will produce
    when run with specific input data.
    """

    def __init__(
        self,
        task_id: str,
        program: str,
        input_data: Any,
        expected_output: Any,
        function_name: str = "main",
        description: Optional[str] = None,
        metadata: Optional[TaskMetadata] = None,
    ):
        """
        Initialize a deduction task.

        Args:
            task_id: Unique identifier for the task
            program: Python code to analyze
            input_data: Input to the program
            expected_output: Expected output of the program
            function_name: Name of the main function to call
            description: Human-readable description
            metadata: Task metadata
        """
        self.program = program
        self.input_data = input_data
        self.expected_output = expected_output
        self.function_name = function_name

        if description is None:
            description = f"Predict the output of the given program with input: {input_data}"

        super().__init__(task_id, TaskType.DEDUCTION, description, metadata)

    def generate_prompt(self) -> str:
        """Generate the prompt for this deduction task."""
        prompt = f"""# Deduction Task

You are given a Python program and an input. Your task is to predict the exact output that this program will produce.

## Program:
```python
{self.program}
```

## Input:
```python
{repr(self.input_data)}
```

## Instructions:
1. Carefully trace through the program execution step by step
2. Consider all variable assignments, function calls, and control flow
3. Predict the exact output that would be printed or returned
4. Provide your answer in the format: OUTPUT: <your_predicted_output>

## Your prediction:"""

        return prompt

    def validate_solution(self, solution: str) -> TaskResult:
        """
        Validate a proposed solution to this deduction task.

        Args:
            solution: The proposed solution string

        Returns:
            TaskResult indicating success/failure and details
        """
        start_time = time.time()

        try:
            # Extract the predicted output from the solution
            predicted_output = self._extract_output_from_solution(solution)
            
            if predicted_output is None:
                return TaskResult(
                    success=False,
                    output=None,
                    error_message="Could not extract output from solution",
                    execution_time=time.time() - start_time,
                )

            # Compare with expected output
            success = self._compare_outputs(predicted_output, self.expected_output)

            return TaskResult(
                success=success,
                output=predicted_output,
                execution_time=time.time() - start_time,
            )

        except Exception as e:
            return TaskResult(
                success=False,
                output=None,
                error_message=str(e),
                execution_time=time.time() - start_time,
            )

    def _extract_output_from_solution(self, solution: str) -> Any:
        """Extract the predicted output from the solution text."""
        # Look for "OUTPUT:" pattern
        output_match = re.search(r"OUTPUT:\s*(.+?)(?:\n|$)", solution, re.IGNORECASE | re.DOTALL)
        
        if not output_match:
            # Try alternative patterns
            for pattern in [r"Answer:\s*(.+?)(?:\n|$)", r"Result:\s*(.+?)(?:\n|$)", r"Prediction:\s*(.+?)(?:\n|$)"]:
                match = re.search(pattern, solution, re.IGNORECASE | re.DOTALL)
                if match:
                    output_match = match
                    break
        
        if not output_match:
            return None

        output_str = output_match.group(1).strip()
        
        # Try to parse as Python literal
        try:
            return ast.literal_eval(output_str)
        except (ValueError, SyntaxError):
            # If it's not a valid Python literal, return as string
            return output_str

    def _compare_outputs(self, predicted: Any, expected: Any) -> bool:
        """Compare predicted output with expected output."""
        # Handle different types of comparisons
        if type(predicted) != type(expected):
            # Try string comparison if types don't match
            return str(predicted).strip() == str(expected).strip()
        
        if isinstance(expected, (list, tuple)):
            if len(predicted) != len(expected):
                return False
            return all(self._compare_outputs(p, e) for p, e in zip(predicted, expected))
        
        if isinstance(expected, dict):
            if set(predicted.keys()) != set(expected.keys()):
                return False
            return all(self._compare_outputs(predicted[k], expected[k]) for k in expected.keys())
        
        if isinstance(expected, float):
            # Handle floating point comparison with tolerance
            return abs(predicted - expected) < 1e-6
        
        return predicted == expected

    def get_ground_truth(self) -> Any:
        """Get the ground truth answer for this task."""
        return self.expected_output

    def compute_reward(self, solution: str, solver_correct: bool) -> float:
        """
        Compute reward for this deduction task.

        Args:
            solution: The attempted solution
            solver_correct: Whether the solver got it correct

        Returns:
            Reward value between 0 and 1
        """
        if solver_correct:
            # Base reward for correct solution
            reward = 1.0
            
            # Bonus for clear reasoning in solution
            if any(keyword in solution.lower() for keyword in 
                  ["step", "trace", "because", "therefore", "first", "then", "finally"]):
                reward *= 1.1  # 10% bonus for showing work
            
            return min(reward, 1.0)
        else:
            # Partial credit based on effort and approach
            effort_indicators = ["step", "trace", "analysis", "consider", "output"]
            effort_score = sum(1 for indicator in effort_indicators 
                             if indicator in solution.lower()) / len(effort_indicators)
            
            return effort_score * 0.2  # Maximum 20% for effort

    def get_complexity_score(self) -> float:
        """Estimate the complexity of this deduction task."""
        base_score = super().get_complexity_score()
        
        # Adjust based on program characteristics
        complexity_factors = 0.0
        
        # Count control flow structures
        control_structures = ["if", "for", "while", "def", "class", "try"]
        for structure in control_structures:
            complexity_factors += self.program.count(structure) * 0.1
        
        # Count lines of code
        loc = len([line for line in self.program.split('\n') if line.strip()])
        complexity_factors += min(loc * 0.02, 0.3)  # Max 0.3 for LOC
        
        # Consider input complexity
        if isinstance(self.input_data, (list, dict)):
            complexity_factors += min(len(str(self.input_data)) * 0.001, 0.2)
        
        return min(base_score + complexity_factors, 1.0)

    def get_learning_objectives(self) -> List[str]:
        """Get the learning objectives this task addresses."""
        objectives = ["program_tracing", "execution_flow", "variable_tracking"]
        
        # Add specific objectives based on program content
        if "def " in self.program:
            objectives.append("function_calls")
        if any(keyword in self.program for keyword in ["if", "elif", "else"]):
            objectives.append("conditional_logic")
        if any(keyword in self.program for keyword in ["for", "while"]):
            objectives.append("loops")
        if "try" in self.program or "except" in self.program:
            objectives.append("exception_handling")
        
        return objectives

    def to_dict(self) -> Dict[str, Any]:
        """Convert task to dictionary representation."""
        base_dict = super().to_dict()
        base_dict.update({
            "program": self.program,
            "input_data": self.input_data,
            "expected_output": self.expected_output,
            "function_name": self.function_name,
        })
        return base_dict

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DeductionTask":
        """Create deduction task instance from dictionary representation."""
        metadata = TaskMetadata(
            difficulty=data["metadata"]["difficulty"],
            estimated_solve_time=data["metadata"].get("estimated_solve_time"),
            tags=data["metadata"].get("tags"),
            created_by=data["metadata"].get("created_by", "proposer"),
            educational_objective=data["metadata"].get("educational_objective"),
        )
        
        return cls(
            task_id=data["task_id"],
            program=data["program"],
            input_data=data["input_data"],
            expected_output=data["expected_output"],
            function_name=data.get("function_name", "main"),
            description=data.get("description"),
            metadata=metadata,
        )