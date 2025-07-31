"""Induction task implementation for AZR."""

from typing import Dict, Any, Optional, List, Tuple
import re
import ast
import time
from dataclasses import dataclass

from .base_task import BaseTask, TaskType, TaskResult, TaskMetadata


@dataclass
class InductionTaskData:
    """Data structure for induction tasks."""
    input_output_pairs: List[Tuple[Any, Any]]
    program_description: str
    expected_program: str
    function_name: str = "solution"


class InductionTask(BaseTask):
    """
    Induction task: Given input/output pairs + description → synthesize program.
    
    The solver must write a program that produces the correct outputs
    for all given inputs, based on the pattern description.
    """

    def __init__(
        self,
        task_id: str,
        input_output_pairs: List[Tuple[Any, Any]],
        program_description: str,
        expected_program: Optional[str] = None,
        function_name: str = "solution",
        description: Optional[str] = None,
        metadata: Optional[TaskMetadata] = None,
    ):
        """
        Initialize an induction task.

        Args:
            task_id: Unique identifier for the task
            input_output_pairs: List of (input, expected_output) pairs
            program_description: High-level description of what the program should do
            expected_program: Reference implementation (optional)
            function_name: Expected name of the solution function
            description: Human-readable description
            metadata: Task metadata
        """
        self.input_output_pairs = input_output_pairs
        self.program_description = program_description
        self.expected_program = expected_program
        self.function_name = function_name

        if description is None:
            description = f"Write a program that {program_description}"

        super().__init__(task_id, TaskType.INDUCTION, description, metadata)

    def generate_prompt(self) -> str:
        """Generate the prompt for this induction task."""
        # Format input-output pairs
        pairs_text = ""
        for i, (inp, out) in enumerate(self.input_output_pairs, 1):
            pairs_text += f"Example {i}:\n"
            pairs_text += f"  Input: {repr(inp)}\n"
            pairs_text += f"  Output: {repr(out)}\n\n"

        prompt = f"""# Induction Task

You need to write a Python function that implements the following behavior:

## Description:
{self.program_description}

## Input-Output Examples:
{pairs_text}

## Instructions:
1. Analyze the input-output examples to understand the pattern
2. Write a Python function named `{self.function_name}` that implements this pattern
3. Your function should work correctly for all the given examples
4. Make sure your code is clean, efficient, and well-structured
5. Include your complete function definition in your response

## Your solution:
```python
def {self.function_name}(input_data):
    # Your implementation here
    pass
```"""

        return prompt

    def validate_solution(self, solution: str) -> TaskResult:
        """
        Validate a proposed solution to this induction task.

        Args:
            solution: The proposed solution string

        Returns:
            TaskResult indicating success/failure and details
        """
        start_time = time.time()

        try:
            # Extract the function code from the solution
            function_code = self._extract_function_from_solution(solution)
            
            if function_code is None:
                return TaskResult(
                    success=False,
                    output=None,
                    error_message="Could not extract function definition from solution",
                    execution_time=time.time() - start_time,
                )

            # Test the function on all input-output pairs
            success, error_msg = self._test_function(function_code)

            return TaskResult(
                success=success,
                output=function_code,
                error_message=error_msg,
                execution_time=time.time() - start_time,
            )

        except Exception as e:
            return TaskResult(
                success=False,
                output=None,
                error_message=str(e),
                execution_time=time.time() - start_time,
            )

    def _extract_function_from_solution(self, solution: str) -> Optional[str]:
        """Extract the function definition from the solution text."""
        # Look for function definition in code blocks
        code_block_pattern = r"```python\s*(.*?)```"
        code_match = re.search(code_block_pattern, solution, re.DOTALL | re.IGNORECASE)
        
        if code_match:
            code = code_match.group(1).strip()
        else:
            # Look for function definition directly
            code = solution

        # Extract function definition
        func_pattern = rf"def\s+{self.function_name}\s*\([^)]*\):[^{{}}]*"
        func_match = re.search(func_pattern, code, re.DOTALL)
        
        if func_match:
            # Get the complete function including indented body
            lines = code.split('\n')
            func_start = None
            for i, line in enumerate(lines):
                if func_match.group(0).split('\n')[0] in line:
                    func_start = i
                    break
            
            if func_start is not None:
                func_lines = [lines[func_start]]
                for i in range(func_start + 1, len(lines)):
                    line = lines[i]
                    if line.strip() == "":
                        func_lines.append(line)
                    elif line.startswith("    ") or line.startswith("\t"):
                        func_lines.append(line)
                    elif line.strip().startswith("#"):
                        func_lines.append(line)
                    else:
                        break
                
                return '\n'.join(func_lines)
        
        return None

    def _test_function(self, function_code: str) -> Tuple[bool, Optional[str]]:
        """Test the function against all input-output pairs."""
        try:
            # Create a safe execution environment
            exec_globals = {
                "__builtins__": {
                    "len": len,
                    "str": str,
                    "int": int,
                    "float": float,
                    "list": list,
                    "dict": dict,
                    "tuple": tuple,
                    "set": set,
                    "abs": abs,
                    "min": min,
                    "max": max,
                    "sum": sum,
                    "sorted": sorted,
                    "reversed": reversed,
                    "enumerate": enumerate,
                    "zip": zip,
                    "range": range,
                    "bool": bool,
                    "round": round,
                    "pow": pow,
                    "divmod": divmod,
                }
            }
            
            # Execute the function definition
            exec(function_code, exec_globals)
            
            # Get the function
            if self.function_name not in exec_globals:
                return False, f"Function '{self.function_name}' not found in solution"
            
            func = exec_globals[self.function_name]
            
            # Test on all input-output pairs
            for i, (test_input, expected_output) in enumerate(self.input_output_pairs):
                try:
                    actual_output = func(test_input)
                    if not self._outputs_equivalent(actual_output, expected_output):
                        return False, f"Test case {i+1} failed: expected {expected_output}, got {actual_output}"
                except Exception as e:
                    return False, f"Test case {i+1} raised exception: {str(e)}"
            
            return True, None
            
        except SyntaxError as e:
            return False, f"Syntax error in function: {str(e)}"
        except Exception as e:
            return False, f"Error executing function: {str(e)}"

    def _outputs_equivalent(self, actual: Any, expected: Any) -> bool:
        """Check if two outputs are equivalent."""
        if type(actual) != type(expected):
            return False
        
        if isinstance(expected, (list, tuple)):
            if len(actual) != len(expected):
                return False
            return all(self._outputs_equivalent(a, e) for a, e in zip(actual, expected))
        
        if isinstance(expected, dict):
            if set(actual.keys()) != set(expected.keys()):
                return False
            return all(self._outputs_equivalent(actual[k], expected[k]) for k in expected.keys())
        
        if isinstance(expected, float):
            return abs(actual - expected) < 1e-6
        
        return actual == expected

    def get_ground_truth(self) -> Any:
        """Get the ground truth answer for this task."""
        return self.expected_program

    def compute_reward(self, solution: str, solver_correct: bool) -> float:
        """
        Compute reward for this induction task.

        Args:
            solution: The attempted solution
            solver_correct: Whether the solver got it correct

        Returns:
            Reward value between 0 and 1
        """
        if solver_correct:
            # Base reward for correct solution
            reward = 1.0
            
            # Bonus for code quality indicators
            quality_indicators = ["#", "return", "def"]  # Comments, explicit returns, proper function def
            quality_score = sum(1 for indicator in quality_indicators 
                              if indicator in solution) / len(quality_indicators)
            reward *= (1.0 + quality_score * 0.1)  # Up to 10% bonus
            
            # Bonus for efficiency (penalize obviously inefficient solutions)
            if "for" in solution and "for" in solution and solution.count("for") > 2:
                reward *= 0.9  # Small penalty for nested loops
            
            return min(reward, 1.0)
        else:
            # Partial credit based on approach and structure
            structure_score = 0.0
            if f"def {self.function_name}" in solution:
                structure_score += 0.3  # Correct function signature
            if "return" in solution:
                structure_score += 0.2  # Has return statement
            if any(keyword in solution for keyword in ["if", "for", "while"]):
                structure_score += 0.2  # Uses control structures
            
            # Check if they attempted to handle the examples
            example_handling = 0.0
            for inp, _ in self.input_output_pairs:
                if str(inp) in solution:
                    example_handling += 0.1
            
            return min(structure_score + example_handling, 0.5)

    def get_complexity_score(self) -> float:
        """Estimate the complexity of this induction task."""
        base_score = super().get_complexity_score()
        
        # Adjust based on task characteristics
        complexity_factors = 0.0
        
        # More examples = potentially more complex pattern
        complexity_factors += min(len(self.input_output_pairs) * 0.05, 0.3)
        
        # Complexity of input/output types
        for inp, out in self.input_output_pairs:
            if isinstance(inp, (list, dict)):
                complexity_factors += 0.1
            if isinstance(out, (list, dict)):
                complexity_factors += 0.1
        
        # Check if pattern is mathematical vs. structural
        if any(isinstance(out, (int, float)) for _, out in self.input_output_pairs):
            if any(isinstance(inp, (int, float)) for inp, _ in self.input_output_pairs):
                complexity_factors += 0.1  # Mathematical operations
        
        return min(base_score + complexity_factors, 1.0)

    def get_learning_objectives(self) -> List[str]:
        """Get the learning objectives this task addresses."""
        objectives = ["program_synthesis", "pattern_recognition", "algorithmic_thinking"]
        
        # Add specific objectives based on input/output patterns
        if any(isinstance(inp, str) for inp, _ in self.input_output_pairs):
            objectives.append("string_processing")
        if any(isinstance(inp, list) for inp, _ in self.input_output_pairs):
            objectives.append("list_manipulation")
        if any(isinstance(out, (int, float)) for _, out in self.input_output_pairs):
            objectives.append("mathematical_operations")
        
        return objectives

    def to_dict(self) -> Dict[str, Any]:
        """Convert task to dictionary representation."""
        base_dict = super().to_dict()
        base_dict.update({
            "input_output_pairs": self.input_output_pairs,
            "program_description": self.program_description,
            "expected_program": self.expected_program,
            "function_name": self.function_name,
        })
        return base_dict

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "InductionTask":
        """Create induction task instance from dictionary representation."""
        metadata = TaskMetadata(
            difficulty=data["metadata"]["difficulty"],
            estimated_solve_time=data["metadata"].get("estimated_solve_time"),
            tags=data["metadata"].get("tags"),
            created_by=data["metadata"].get("created_by", "proposer"),
            educational_objective=data["metadata"].get("educational_objective"),
        )
        
        return cls(
            task_id=data["task_id"],
            input_output_pairs=data["input_output_pairs"],
            program_description=data["program_description"],
            expected_program=data.get("expected_program"),
            function_name=data.get("function_name", "solution"),
            description=data.get("description"),
            metadata=metadata,
        )