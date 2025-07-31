"""Abduction task implementation for AZR."""

from typing import Dict, Any, Optional, List, Union
import re
import ast
import time
from dataclasses import dataclass

from .base_task import BaseTask, TaskType, TaskResult, TaskMetadata


@dataclass
class AbductionTaskData:
    """Data structure for abduction tasks."""
    program: str
    expected_output: Any
    input_constraints: Optional[Dict[str, Any]] = None
    function_name: str = "main"


class AbductionTask(BaseTask):
    """
    Abduction task: Given program + output → infer input.
    
    The solver must determine what input would produce the given output
    when the program is executed.
    """

    def __init__(
        self,
        task_id: str,
        program: str,
        expected_output: Any,
        valid_inputs: List[Any],
        input_constraints: Optional[Dict[str, Any]] = None,
        function_name: str = "main",
        description: Optional[str] = None,
        metadata: Optional[TaskMetadata] = None,
    ):
        """
        Initialize an abduction task.

        Args:
            task_id: Unique identifier for the task
            program: Python code to analyze
            expected_output: The output that should be produced
            valid_inputs: List of valid inputs that produce the expected output
            input_constraints: Constraints on the input format/type
            function_name: Name of the main function to call
            description: Human-readable description
            metadata: Task metadata
        """
        self.program = program
        self.expected_output = expected_output
        self.valid_inputs = valid_inputs
        self.input_constraints = input_constraints or {}
        self.function_name = function_name

        if description is None:
            description = f"Find an input that produces the output: {expected_output}"

        super().__init__(task_id, TaskType.ABDUCTION, description, metadata)

    def generate_prompt(self) -> str:
        """Generate the prompt for this abduction task."""
        constraints_text = ""
        if self.input_constraints:
            constraints_text = f"\n## Input Constraints:\n"
            for key, value in self.input_constraints.items():
                constraints_text += f"- {key}: {value}\n"

        prompt = f"""# Abduction Task

You are given a Python program and its expected output. Your task is to find an input that, when passed to this program, will produce the specified output.

## Program:
```python
{self.program}
```

## Expected Output:
```python
{repr(self.expected_output)}
```
{constraints_text}
## Instructions:
1. Analyze the program to understand its logic and behavior
2. Work backwards from the expected output to determine what input would produce it
3. Consider the data types, ranges, and constraints
4. Provide your answer in the format: INPUT: <your_proposed_input>

## Your answer:"""

        return prompt

    def validate_solution(self, solution: str) -> TaskResult:
        """
        Validate a proposed solution to this abduction task.

        Args:
            solution: The proposed solution string

        Returns:
            TaskResult indicating success/failure and details
        """
        start_time = time.time()

        try:
            # Extract the proposed input from the solution
            proposed_input = self._extract_input_from_solution(solution)
            
            if proposed_input is None:
                return TaskResult(
                    success=False,
                    output=None,
                    error_message="Could not extract input from solution",
                    execution_time=time.time() - start_time,
                )

            # Validate input constraints
            if not self._validate_input_constraints(proposed_input):
                return TaskResult(
                    success=False,
                    output=proposed_input,
                    error_message="Input does not satisfy constraints",
                    execution_time=time.time() - start_time,
                )

            # Check if this input is in our valid set or produces correct output
            success = self._is_valid_input(proposed_input)

            return TaskResult(
                success=success,
                output=proposed_input,
                execution_time=time.time() - start_time,
            )

        except Exception as e:
            return TaskResult(
                success=False,
                output=None,
                error_message=str(e),
                execution_time=time.time() - start_time,
            )

    def _extract_input_from_solution(self, solution: str) -> Any:
        """Extract the proposed input from the solution text."""
        # Look for "INPUT:" pattern
        input_match = re.search(r"INPUT:\s*(.+?)(?:\n|$)", solution, re.IGNORECASE | re.DOTALL)
        
        if not input_match:
            # Try alternative patterns
            for pattern in [r"Answer:\s*(.+?)(?:\n|$)", r"Result:\s*(.+?)(?:\n|$)", r"Input:\s*(.+?)(?:\n|$)"]:
                match = re.search(pattern, solution, re.IGNORECASE | re.DOTALL)
                if match:
                    input_match = match
                    break
        
        if not input_match:
            return None

        input_str = input_match.group(1).strip()
        
        # Try to parse as Python literal
        try:
            return ast.literal_eval(input_str)
        except (ValueError, SyntaxError):
            # If it's not a valid Python literal, return as string
            return input_str

    def _validate_input_constraints(self, proposed_input: Any) -> bool:
        """Validate that the proposed input satisfies constraints."""
        if not self.input_constraints:
            return True

        # Check type constraints
        if "type" in self.input_constraints:
            expected_type = self.input_constraints["type"]
            if expected_type == "int" and not isinstance(proposed_input, int):
                return False
            elif expected_type == "str" and not isinstance(proposed_input, str):
                return False
            elif expected_type == "list" and not isinstance(proposed_input, list):
                return False
            elif expected_type == "dict" and not isinstance(proposed_input, dict):
                return False

        # Check range constraints
        if "min_value" in self.input_constraints:
            if isinstance(proposed_input, (int, float)):
                if proposed_input < self.input_constraints["min_value"]:
                    return False

        if "max_value" in self.input_constraints:
            if isinstance(proposed_input, (int, float)):
                if proposed_input > self.input_constraints["max_value"]:
                    return False

        # Check length constraints
        if "min_length" in self.input_constraints:
            if hasattr(proposed_input, "__len__"):
                if len(proposed_input) < self.input_constraints["min_length"]:
                    return False

        if "max_length" in self.input_constraints:
            if hasattr(proposed_input, "__len__"):
                if len(proposed_input) > self.input_constraints["max_length"]:
                    return False

        return True

    def _is_valid_input(self, proposed_input: Any) -> bool:
        """Check if the proposed input is valid (produces expected output)."""
        # First check if it's in our known valid inputs
        for valid_input in self.valid_inputs:
            if self._inputs_equivalent(proposed_input, valid_input):
                return True

        # If not in known valid inputs, we could theoretically test it
        # by executing the program, but for safety we'll stick to known valid inputs
        return False

    def _inputs_equivalent(self, input1: Any, input2: Any) -> bool:
        """Check if two inputs are equivalent."""
        if type(input1) != type(input2):
            return False
        
        if isinstance(input1, (list, tuple)):
            if len(input1) != len(input2):
                return False
            return all(self._inputs_equivalent(i1, i2) for i1, i2 in zip(input1, input2))
        
        if isinstance(input1, dict):
            if set(input1.keys()) != set(input2.keys()):
                return False
            return all(self._inputs_equivalent(input1[k], input2[k]) for k in input1.keys())
        
        if isinstance(input1, float):
            return abs(input1 - input2) < 1e-6
        
        return input1 == input2

    def get_ground_truth(self) -> Any:
        """Get the ground truth answer for this task."""
        # For abduction tasks, there might be multiple valid answers
        return self.valid_inputs[0] if self.valid_inputs else None

    def compute_reward(self, solution: str, solver_correct: bool) -> float:
        """
        Compute reward for this abduction task.

        Args:
            solution: The attempted solution
            solver_correct: Whether the solver got it correct

        Returns:
            Reward value between 0 and 1
        """
        if solver_correct:
            # Base reward for correct solution
            reward = 1.0
            
            # Bonus for showing reasoning
            reasoning_indicators = ["because", "since", "therefore", "analysis", "backwards", "trace"]
            if any(indicator in solution.lower() for indicator in reasoning_indicators):
                reward *= 1.1  # 10% bonus for showing reasoning
            
            return min(reward, 1.0)
        else:
            # Partial credit for valid approach even if wrong answer
            approach_indicators = ["analyze", "backwards", "reverse", "output", "input"]
            approach_score = sum(1 for indicator in approach_indicators 
                               if indicator in solution.lower()) / len(approach_indicators)
            
            # Check if they understood the constraint requirements
            constraint_understanding = 0.0
            if self.input_constraints:
                for constraint in self.input_constraints.keys():
                    if constraint in solution.lower():
                        constraint_understanding += 0.2
            
            return min(approach_score * 0.3 + constraint_understanding, 0.4)

    def get_complexity_score(self) -> float:
        """Estimate the complexity of this abduction task."""
        base_score = super().get_complexity_score()
        
        # Adjust based on program characteristics
        complexity_factors = 0.0
        
        # More complex if program has multiple paths to same output
        if len(self.valid_inputs) > 1:
            complexity_factors += 0.2
        
        # Count complexity of program logic
        complex_operations = ["**", "*", "/", "%", "//"]
        for op in complex_operations:
            complexity_factors += self.program.count(op) * 0.05
        
        # Consider constraint complexity
        if self.input_constraints:
            complexity_factors += len(self.input_constraints) * 0.1
        
        return min(base_score + complexity_factors, 1.0)

    def get_learning_objectives(self) -> List[str]:
        """Get the learning objectives this task addresses."""
        objectives = ["reverse_engineering", "logical_reasoning", "program_analysis"]
        
        # Add specific objectives based on program content
        if any(op in self.program for op in ["+", "-", "*", "/", "**"]):
            objectives.append("arithmetic_operations")
        if any(keyword in self.program for keyword in ["if", "elif", "else"]):
            objectives.append("conditional_analysis")
        if "def " in self.program:
            objectives.append("function_behavior")
        
        return objectives

    def to_dict(self) -> Dict[str, Any]:
        """Convert task to dictionary representation."""
        base_dict = super().to_dict()
        base_dict.update({
            "program": self.program,
            "expected_output": self.expected_output,
            "valid_inputs": self.valid_inputs,
            "input_constraints": self.input_constraints,
            "function_name": self.function_name,
        })
        return base_dict

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AbductionTask":
        """Create abduction task instance from dictionary representation."""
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
            expected_output=data["expected_output"],
            valid_inputs=data["valid_inputs"],
            input_constraints=data.get("input_constraints"),
            function_name=data.get("function_name", "main"),
            description=data.get("description"),
            metadata=metadata,
        )