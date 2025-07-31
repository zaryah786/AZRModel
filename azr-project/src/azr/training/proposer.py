"""Proposer implementation for AZR task generation."""

import random
import re
import json
from typing import Dict, Any, List, Optional, Tuple
from collections import defaultdict
import ast

from ..models import BaseModel
from ..tasks import BaseTask, TaskType
from ..training.buffer import TaskBuffer
from ..utils import get_logger

logger = get_logger(__name__)


class Proposer:
    """
    Proposer component that generates new reasoning tasks using LLM.
    
    This implements the AZR proposer methodology:
    1. Uses reference tasks from buffer for context
    2. Generates diverse program-input pairs
    3. Validates tasks before adding to buffer
    4. Promotes task diversity and appropriate difficulty
    """

    def __init__(self, model: BaseModel, config: Dict[str, Any], task_buffer: TaskBuffer):
        self.model = model
        self.config = config
        self.task_buffer = task_buffer
        
        # Generation parameters
        self.temperature = config.get("temperature", 0.8)
        self.top_p = config.get("top_p", 0.9)
        self.max_tokens = config.get("max_tokens", 512)
        self.k_references = config.get("k_references", 6)
        
        # Task generation tracking
        self.generation_stats = {
            "total_attempts": 0,
            "successful_generations": 0,
            "failed_generations": 0,
            "generation_errors": defaultdict(int),
        }

    def propose_tasks(
        self,
        task_types: List[TaskType],
        num_tasks_per_type: int = 3
    ) -> List[BaseTask]:
        """
        Generate new tasks for specified types.

        Args:
            task_types: List of task types to generate
            num_tasks_per_type: Number of tasks to generate per type

        Returns:
            List of successfully generated and validated tasks
        """
        proposed_tasks = []
        
        for task_type in task_types:
            logger.debug(f"Generating {num_tasks_per_type} {task_type.value} tasks")
            
            for _ in range(num_tasks_per_type):
                try:
                    task = self._generate_task_of_type(task_type)
                    if task:
                        proposed_tasks.append(task)
                        logger.debug(f"Successfully generated {task_type.value} task: {task.task_id}")
                    else:
                        logger.debug(f"Failed to generate {task_type.value} task")
                
                except Exception as e:
                    logger.error(f"Error generating {task_type.value} task: {str(e)}")
                    self.generation_stats["failed_generations"] += 1
                    self.generation_stats["generation_errors"][str(e)] += 1

        logger.info(f"Generated {len(proposed_tasks)} tasks successfully")
        return proposed_tasks

    def _generate_task_of_type(self, task_type: TaskType) -> Optional[BaseTask]:
        """Generate a single task of the specified type."""
        self.generation_stats["total_attempts"] += 1
        
        # Get reference tasks from buffer
        references = self.task_buffer.sample_references(task_type, self.k_references)
        
        # Generate program and inputs using LLM
        if task_type == TaskType.DEDUCTION:
            program, inputs = self._generate_deduction_program_and_inputs(references)
            if program and inputs:
                task = self.task_buffer.propose_and_validate_task(
                    program, inputs, task_type, "main"
                )
                if task:
                    self.generation_stats["successful_generations"] += 1
                    return task
        
        elif task_type == TaskType.ABDUCTION:
            program, inputs = self._generate_abduction_program_and_inputs(references)
            if program and inputs:
                task = self.task_buffer.propose_and_validate_task(
                    program, inputs, task_type, "main"
                )
                if task:
                    self.generation_stats["successful_generations"] += 1
                    return task
        
        elif task_type == TaskType.INDUCTION:
            program, inputs = self._generate_induction_program_and_inputs(references)
            if program and inputs:
                task = self.task_buffer.propose_and_validate_task(
                    program, inputs, task_type, "main"
                )
                if task:
                    self.generation_stats["successful_generations"] += 1
                    return task

        self.generation_stats["failed_generations"] += 1
        return None

    def _generate_deduction_program_and_inputs(
        self, references: List[BaseTask]
    ) -> Tuple[Optional[str], Optional[List[Any]]]:
        """Generate program and input for deduction task."""
        
        # Create reference context
        reference_context = self._format_deduction_references(references)
        
        prompt = f"""<think>
I need to generate a new deduction task. In deduction tasks, I provide a program and an input, and the solver must predict the output.

I should create a program that:
1. Is different from the reference examples
2. Has clear, deterministic logic
3. Is not too simple or too complex
4. Uses safe Python operations only

Here are some reference examples:
{reference_context}

Let me create a new program with different logic...
</think>

Generate a new deduction task by creating a Python program and input.

<answer>
Program:
```python
def main(x):
    # Your new program logic here
    pass
```

Input: [your_input_value]
</answer>"""

        try:
            response = self.model.generate(
                prompt,
                max_new_tokens=self.max_tokens,
                temperature=self.temperature,
                top_p=self.top_p,
                do_sample=True
            )[0]

            # Extract program and input from response
            program = self._extract_program_from_response(response)
            input_value = self._extract_input_from_response(response)
            
            if program and input_value is not None:
                return program, [input_value]
            
        except Exception as e:
            logger.debug(f"Error generating deduction task: {str(e)}")
            self.generation_stats["generation_errors"][f"deduction_error: {str(e)}"] += 1

        return None, None

    def _generate_abduction_program_and_inputs(
        self, references: List[BaseTask]
    ) -> Tuple[Optional[str], Optional[List[Any]]]:
        """Generate program and inputs for abduction task."""
        
        reference_context = self._format_abduction_references(references)
        
        prompt = f"""<think>
I need to generate a new abduction task. In abduction tasks, I provide a program and its output, and the solver must infer what input would produce that output.

For this to work well, I need:
1. A program that can have multiple valid inputs producing the same output (like x^2, abs(x), etc.)
2. At least 2-3 different inputs that produce the same output
3. Clear, deterministic logic

Reference examples:
{reference_context}

Let me create a program that naturally has multiple inputs producing the same output...
</think>

Generate a new abduction task by creating a Python program and multiple inputs that produce the same output.

<answer>
Program:
```python
def main(x):
    # Program that can have multiple inputs with same output
    pass
```

Inputs: [input1, input2, input3]  # These should all produce the same output
</answer>"""

        try:
            response = self.model.generate(
                prompt,
                max_new_tokens=self.max_tokens,
                temperature=self.temperature,
                top_p=self.top_p,
                do_sample=True
            )[0]

            program = self._extract_program_from_response(response)
            inputs = self._extract_multiple_inputs_from_response(response)
            
            if program and inputs and len(inputs) >= 2:
                return program, inputs
            
        except Exception as e:
            logger.debug(f"Error generating abduction task: {str(e)}")
            self.generation_stats["generation_errors"][f"abduction_error: {str(e)}"] += 1

        return None, None

    def _generate_induction_program_and_inputs(
        self, references: List[BaseTask]
    ) -> Tuple[Optional[str], Optional[List[Any]]]:
        """Generate program and inputs for induction task."""
        
        reference_context = self._format_induction_references(references)
        
        prompt = f"""<think>
I need to generate a new induction task. In induction tasks, I provide input-output pairs and a description, and the solver must write a program that matches the pattern.

I should create:
1. A clear program with recognizable logic
2. At least 3-4 input-output pairs that demonstrate the pattern
3. Inputs that are diverse enough to show the pattern clearly

Reference examples:
{reference_context}

Let me think of a clear pattern and generate appropriate examples...
</think>

Generate a new induction task by creating a Python program and multiple input-output pairs that demonstrate the pattern.

<answer>
Program:
```python
def main(x):
    # The pattern implementation
    pass
```

Test Cases:
Input: value1 → Output: result1
Input: value2 → Output: result2
Input: value3 → Output: result3
Input: value4 → Output: result4
</answer>"""

        try:
            response = self.model.generate(
                prompt,
                max_new_tokens=self.max_tokens,
                temperature=self.temperature,
                top_p=self.top_p,
                do_sample=True
            )[0]

            program = self._extract_program_from_response(response)
            inputs = self._extract_induction_inputs_from_response(response)
            
            if program and inputs and len(inputs) >= 3:
                return program, inputs
            
        except Exception as e:
            logger.debug(f"Error generating induction task: {str(e)}")
            self.generation_stats["generation_errors"][f"induction_error: {str(e)}"] += 1

        return None, None

    def _format_deduction_references(self, references: List[BaseTask]) -> str:
        """Format reference deduction tasks for prompting."""
        if not references:
            return "No reference tasks available."
        
        context = "Reference Deduction Tasks:\n"
        for i, ref in enumerate(references[:3], 1):  # Show max 3 references
            if hasattr(ref, 'program') and hasattr(ref, 'input_data'):
                context += f"\nExample {i}:\n"
                context += f"Program: {ref.program}\n"
                context += f"Input: {ref.input_data}\n"
        
        return context

    def _format_abduction_references(self, references: List[BaseTask]) -> str:
        """Format reference abduction tasks for prompting."""
        if not references:
            return "No reference tasks available."
        
        context = "Reference Abduction Tasks:\n"
        for i, ref in enumerate(references[:3], 1):
            if hasattr(ref, 'program') and hasattr(ref, 'valid_inputs'):
                context += f"\nExample {i}:\n"
                context += f"Program: {ref.program}\n"
                context += f"Valid Inputs: {ref.valid_inputs}\n"
        
        return context

    def _format_induction_references(self, references: List[BaseTask]) -> str:
        """Format reference induction tasks for prompting."""
        if not references:
            return "No reference tasks available."
        
        context = "Reference Induction Tasks:\n"
        for i, ref in enumerate(references[:3], 1):
            if hasattr(ref, 'input_output_pairs'):
                context += f"\nExample {i}:\n"
                context += f"I/O Pairs: {ref.input_output_pairs[:3]}\n"  # Show first 3 pairs
        
        return context

    def _extract_program_from_response(self, response: str) -> Optional[str]:
        """Extract Python program from LLM response."""
        # Look for code blocks
        code_pattern = r"```python\s*(.*?)```"
        matches = re.findall(code_pattern, response, re.DOTALL | re.IGNORECASE)
        
        if matches:
            program = matches[0].strip()
            
            # Validate basic syntax
            try:
                ast.parse(program)
                return program
            except SyntaxError:
                logger.debug("Generated program has syntax errors")
                return None
        
        return None

    def _extract_input_from_response(self, response: str) -> Optional[Any]:
        """Extract single input value from LLM response."""
        # Look for "Input:" pattern
        input_pattern = r"Input:\s*([^\n]+)"
        match = re.search(input_pattern, response, re.IGNORECASE)
        
        if match:
            input_str = match.group(1).strip()
            try:
                # Try to evaluate as Python literal
                return ast.literal_eval(input_str)
            except (ValueError, SyntaxError):
                # If not a literal, try parsing as number or string
                try:
                    return int(input_str)
                except ValueError:
                    try:
                        return float(input_str)
                    except ValueError:
                        return input_str.strip('"\'')
        
        return None

    def _extract_multiple_inputs_from_response(self, response: str) -> Optional[List[Any]]:
        """Extract multiple input values from LLM response."""
        # Look for "Inputs:" pattern with list
        inputs_pattern = r"Inputs:\s*\[(.*?)\]"
        match = re.search(inputs_pattern, response, re.IGNORECASE)
        
        if match:
            inputs_str = match.group(1).strip()
            try:
                # Try to evaluate as Python list
                inputs = ast.literal_eval(f"[{inputs_str}]")
                return inputs if isinstance(inputs, list) else [inputs]
            except (ValueError, SyntaxError):
                # Try to split by comma and parse individual values
                parts = [part.strip() for part in inputs_str.split(',')]
                parsed_inputs = []
                for part in parts:
                    try:
                        parsed_inputs.append(ast.literal_eval(part))
                    except (ValueError, SyntaxError):
                        try:
                            parsed_inputs.append(int(part))
                        except ValueError:
                            try:
                                parsed_inputs.append(float(part))
                            except ValueError:
                                parsed_inputs.append(part.strip('"\''))
                return parsed_inputs if parsed_inputs else None
        
        return None

    def _extract_induction_inputs_from_response(self, response: str) -> Optional[List[Any]]:
        """Extract inputs for induction task from test cases in response."""
        # Look for test case patterns
        test_pattern = r"Input:\s*([^\n]+?)(?:\s*→\s*Output:|\s*Output:)"
        matches = re.findall(test_pattern, response, re.IGNORECASE)
        
        if matches:
            inputs = []
            for match in matches:
                try:
                    input_val = ast.literal_eval(match.strip())
                    inputs.append(input_val)
                except (ValueError, SyntaxError):
                    try:
                        inputs.append(int(match.strip()))
                    except ValueError:
                        try:
                            inputs.append(float(match.strip()))
                        except ValueError:
                            inputs.append(match.strip().strip('"\''))
            
            return inputs if inputs else None
        
        return None

    def get_task_generation_prompt(self, task: BaseTask) -> str:
        """Get the prompt used to generate a task (for RL training)."""
        return f"Generate a {task.task_type.value} task using reference-based prompting"

    def get_generation_stats(self) -> Dict[str, Any]:
        """Get task generation statistics."""
        total = self.generation_stats["total_attempts"]
        stats = self.generation_stats.copy()
        
        if total > 0:
            stats["success_rate"] = stats["successful_generations"] / total
            stats["failure_rate"] = stats["failed_generations"] / total
        else:
            stats["success_rate"] = 0.0
            stats["failure_rate"] = 0.0
        
        return stats

    def reset_stats(self):
        """Reset generation statistics."""
        self.generation_stats = {
            "total_attempts": 0,
            "successful_generations": 0,
            "failed_generations": 0,
            "generation_errors": defaultdict(int),
        }