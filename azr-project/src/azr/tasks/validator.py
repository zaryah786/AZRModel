"""Task validation utilities for AZR."""

import ast
import time
from typing import Dict, Any, Optional, List, Tuple

from .base_task import TaskResult, BaseTask
from ..environment import ProgramExecutor
from ..utils import get_logger

logger = get_logger(__name__)


class TaskValidator:
    """Validates complete tasks for correctness and quality using safe execution."""

    def __init__(self, executor: Optional[ProgramExecutor] = None):
        """
        Initialize the task validator.

        Args:
            executor: Program executor for safe code execution
        """
        self.executor = executor or ProgramExecutor(timeout=10.0)
        self.validation_stats = {
            "total_validations": 0,
            "successful_validations": 0,
            "failed_validations": 0,
            "safety_violations": 0,
            "execution_failures": 0,
        }

    def validate_task(self, task: BaseTask) -> Dict[str, Any]:
        """
        Validate a complete task for quality and correctness.

        Args:
            task: Task instance to validate

        Returns:
            Dictionary with validation results
        """
        self.validation_stats["total_validations"] += 1
        
        validation_results = {
            "valid": True,
            "errors": [],
            "warnings": [],
            "quality_score": 0.0,
            "complexity_score": task.get_complexity_score(),
            "safety_check": True,
            "execution_check": True,
            "determinism_check": True,
        }

        try:
            # Basic validation
            self._validate_basic_requirements(task, validation_results)

            # Task-specific validation
            if hasattr(task, 'program'):
                self._validate_program_task(task, validation_results)
            
            # Quality assessment
            quality_score = self._assess_task_quality(task)
            validation_results["quality_score"] = quality_score

            if quality_score < 0.3:
                validation_results["warnings"].append("Low quality task")

            # Update stats
            if validation_results["valid"]:
                self.validation_stats["successful_validations"] += 1
            else:
                self.validation_stats["failed_validations"] += 1

        except Exception as e:
            validation_results["valid"] = False
            validation_results["errors"].append(f"Validation error: {str(e)}")
            self.validation_stats["failed_validations"] += 1
            logger.error(f"Task validation failed: {str(e)}")

        return validation_results

    def _validate_basic_requirements(self, task: BaseTask, validation_results: Dict[str, Any]):
        """Validate basic task requirements."""
        if not task.task_id:
            validation_results["errors"].append("Task ID is required")
            validation_results["valid"] = False

        if not task.description:
            validation_results["errors"].append("Task description is required")
            validation_results["valid"] = False

        if not task.metadata:
            validation_results["warnings"].append("Task metadata is missing")

    def _validate_program_task(self, task: BaseTask, validation_results: Dict[str, Any]):
        """Validate tasks that involve program code."""
        if not hasattr(task, 'program') or not task.program:
            validation_results["errors"].append("Program code is required")
            validation_results["valid"] = False
            return

        # Check code safety
        is_safe, safety_error = self._validate_code_safety(task.program)
        if not is_safe:
            validation_results["errors"].append(f"Unsafe code: {safety_error}")
            validation_results["valid"] = False
            validation_results["safety_check"] = False
            self.validation_stats["safety_violations"] += 1
            return

        # Test program execution
        self._validate_program_execution(task, validation_results)

        # Check code quality metrics
        self._validate_code_quality(task.program, validation_results)

    def _validate_code_safety(self, code: str) -> Tuple[bool, Optional[str]]:
        """
        Check if code is safe to execute.

        Args:
            code: Python code to validate

        Returns:
            Tuple of (is_safe, error_message)
        """
        try:
            # Parse the code into AST
            tree = ast.parse(code)
        except SyntaxError as e:
            return False, f"Syntax error: {str(e)}"

        # Use the sandbox's safety check
        return self.executor.sandbox._is_code_safe(code), None

    def _validate_program_execution(self, task: BaseTask, validation_results: Dict[str, Any]):
        """Validate program execution with task-specific logic."""
        from .deduction import DeductionTask
        from .abduction import AbductionTask
        from .induction import InductionTask

        if isinstance(task, DeductionTask):
            self._validate_deduction_task(task, validation_results)
        elif isinstance(task, AbductionTask):
            self._validate_abduction_task(task, validation_results)
        elif isinstance(task, InductionTask):
            self._validate_induction_task(task, validation_results)

    def _validate_deduction_task(self, task, validation_results: Dict[str, Any]):
        """Validate deduction task execution."""
        # Test if program with input produces expected output
        success, actual_output, metadata = self.executor.execute_program(
            task.program, task.input_data, "main"
        )

        if not success:
            validation_results["errors"].append(f"Program execution failed: {metadata.get('stderr', 'Unknown error')}")
            validation_results["valid"] = False
            validation_results["execution_check"] = False
            self.validation_stats["execution_failures"] += 1
            return

        # Check if output matches expected
        if not self.executor._outputs_equal(actual_output, task.expected_output):
            validation_results["errors"].append(
                f"Output mismatch: expected {task.expected_output}, got {actual_output}"
            )
            validation_results["valid"] = False

        # Test determinism
        is_deterministic, det_results = self.executor.test_program_determinism(
            task.program, [task.input_data], "main", num_runs=3
        )
        if not is_deterministic:
            validation_results["warnings"].append("Program produces non-deterministic output")
            validation_results["determinism_check"] = False

    def _validate_abduction_task(self, task, validation_results: Dict[str, Any]):
        """Validate abduction task execution."""
        # Test all valid inputs to ensure they produce expected output
        for valid_input in task.valid_inputs:
            success, actual_output, metadata = self.executor.execute_program(
                task.program, valid_input, "main"
            )

            if not success:
                validation_results["errors"].append(
                    f"Program execution failed with input {valid_input}: {metadata.get('stderr', 'Unknown error')}"
                )
                validation_results["valid"] = False
                validation_results["execution_check"] = False
                self.validation_stats["execution_failures"] += 1
                continue

            if not self.executor._outputs_equal(actual_output, task.expected_output):
                validation_results["errors"].append(
                    f"Valid input {valid_input} produces wrong output: expected {task.expected_output}, got {actual_output}"
                )
                validation_results["valid"] = False

    def _validate_induction_task(self, task, validation_results: Dict[str, Any]):
        """Validate induction task execution."""
        if not task.input_output_pairs:
            validation_results["errors"].append("No input-output pairs provided")
            validation_results["valid"] = False
            return

        # If we have an expected program, test it
        if task.expected_program:
            all_correct, test_results = self.executor.validate_program_io_pairs(
                task.expected_program, task.input_output_pairs, task.function_name
            )

            if not all_correct:
                validation_results["warnings"].append(
                    f"Expected program fails on {test_results['failed_pairs']} pairs"
                )

    def _validate_code_quality(self, program: str, validation_results: Dict[str, Any]):
        """Validate code quality metrics."""
        lines = [line.strip() for line in program.split('\n') if line.strip()]
        
        if len(lines) < 3:
            validation_results["warnings"].append("Program is very short")
        
        if len(lines) > 50:
            validation_results["warnings"].append("Program is very long")

        # Check for basic structure
        if 'def ' not in program:
            validation_results["warnings"].append("No function definition found")

    def _assess_task_quality(self, task: BaseTask) -> float:
        """Assess overall task quality (0-1 score)."""
        quality_factors = []

        # Description quality
        if task.description and len(task.description) > 20:
            quality_factors.append(0.2)
        else:
            quality_factors.append(0.0)

        # Metadata completeness
        if task.metadata and task.metadata.tags:
            quality_factors.append(0.1)
        else:
            quality_factors.append(0.0)

        # Educational value
        if task.metadata and task.metadata.educational_objective:
            quality_factors.append(0.2)
        else:
            quality_factors.append(0.1)

        # Complexity appropriateness
        complexity = task.get_complexity_score()
        if 0.2 <= complexity <= 0.8:  # Good complexity range
            quality_factors.append(0.3)
        else:
            quality_factors.append(0.1)

        # Learning objectives
        objectives = task.get_learning_objectives()
        if len(objectives) >= 2:
            quality_factors.append(0.2)
        else:
            quality_factors.append(0.1)

        return sum(quality_factors)

    def validate_proposed_task(
        self,
        program: str,
        inputs: List[Any],
        function_name: str = "main"
    ) -> Tuple[bool, str, Optional[List[Any]]]:
        """
        Validate a proposed task triplet during training.

        Args:
            program: Python program code
            inputs: List of inputs to test
            function_name: Name of main function

        Returns:
            Tuple of (is_valid, error_message, outputs)
        """
        try:
            # Check code safety first
            is_safe, safety_error = self._validate_code_safety(program)
            if not is_safe:
                return False, f"Unsafe code: {safety_error}", None

            # Execute program for all inputs to get outputs
            outputs = []
            for input_data in inputs:
                success, output, metadata = self.executor.execute_program(
                    program, input_data, function_name
                )

                if not success:
                    return False, f"Execution failed: {metadata.get('stderr', 'Unknown error')}", None

                outputs.append(output)

            # Test determinism
            is_deterministic, det_results = self.executor.test_program_determinism(
                program, inputs[:3], function_name, num_runs=2  # Quick determinism check
            )

            if not is_deterministic:
                return False, "Program is non-deterministic", None

            return True, "", outputs

        except Exception as e:
            return False, f"Validation error: {str(e)}", None

    def validate_task_collection(self, tasks: List[BaseTask]) -> Dict[str, Any]:
        """
        Validate a collection of tasks for balance and diversity.

        Args:
            tasks: List of tasks to validate

        Returns:
            Dictionary with collection validation results
        """
        collection_results = {
            "valid": True,
            "task_count": len(tasks),
            "diversity_score": 0.0,
            "balance_score": 0.0,
            "recommendations": [],
            "type_distribution": {},
            "difficulty_distribution": {},
        }

        if not tasks:
            collection_results["valid"] = False
            collection_results["recommendations"].append("Collection is empty")
            return collection_results

        # Analyze task type distribution
        task_types = [task.task_type.value for task in tasks]
        unique_types = set(task_types)
        type_diversity = len(unique_types) / 3.0  # 3 possible types
        
        for task_type in unique_types:
            collection_results["type_distribution"][task_type] = task_types.count(task_type)

        # Analyze difficulty distribution
        difficulties = [task.metadata.difficulty.value for task in tasks if task.metadata]
        unique_difficulties = set(difficulties)
        
        for difficulty in unique_difficulties:
            collection_results["difficulty_distribution"][difficulty] = difficulties.count(difficulty)
        
        if len(unique_difficulties) > 1:
            max_count = max(difficulties.count(d) for d in unique_difficulties)
            min_count = min(difficulties.count(d) for d in unique_difficulties)
            balance_score = 1.0 - (max_count - min_count) / len(tasks)
        else:
            balance_score = 0.5  # Neutral balance for single difficulty

        collection_results["diversity_score"] = type_diversity
        collection_results["balance_score"] = balance_score

        # Generate recommendations
        if type_diversity < 0.5:
            collection_results["recommendations"].append("Add more diverse task types")
        
        if balance_score < 0.5:
            collection_results["recommendations"].append("Balance task difficulties better")

        if len(tasks) < 10:
            collection_results["recommendations"].append("Consider adding more tasks")

        return collection_results

    def get_validation_stats(self) -> Dict[str, Any]:
        """Get validation statistics."""
        total = self.validation_stats["total_validations"]
        if total == 0:
            return self.validation_stats

        stats = self.validation_stats.copy()
        stats["success_rate"] = stats["successful_validations"] / total
        stats["failure_rate"] = stats["failed_validations"] / total
        stats["safety_violation_rate"] = stats["safety_violations"] / total
        stats["execution_failure_rate"] = stats["execution_failures"] / total

        return stats

    def reset_stats(self):
        """Reset validation statistics."""
        self.validation_stats = {
            "total_validations": 0,
            "successful_validations": 0,
            "failed_validations": 0,
            "safety_violations": 0,
            "execution_failures": 0,
        }