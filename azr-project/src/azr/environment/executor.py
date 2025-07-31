"""Program executor for AZR tasks."""

import ast
import time
from typing import Any, Dict, List, Optional, Tuple, Union
import json

from .sandbox import CodeSandbox
from ..utils import get_logger

logger = get_logger(__name__)


class ProgramExecutor:
    """
    Executes programs for AZR tasks with proper validation and safety.
    
    This executor handles:
    1. Safe program execution with timeouts
    2. Input/output validation and formatting
    3. Determinism checking
    4. Error handling and reporting
    """

    def __init__(self, timeout: float = 10.0):
        self.sandbox = CodeSandbox(timeout=timeout)
        self.execution_stats = {
            "total_executions": 0,
            "successful_executions": 0,
            "failed_executions": 0,
            "timeout_errors": 0,
            "syntax_errors": 0,
        }

    def execute_program(
        self,
        program: str,
        input_data: Any,
        function_name: str = "main"
    ) -> Tuple[bool, Any, Dict[str, Any]]:
        """
        Execute a program with given input.

        Args:
            program: Python program code
            input_data: Input to pass to the program
            function_name: Name of the main function to call

        Returns:
            Tuple of (success, output, metadata)
        """
        start_time = time.time()
        self.execution_stats["total_executions"] += 1

        metadata = {
            "execution_time": 0.0,
            "stdout": "",
            "stderr": "",
            "error_type": None,
        }

        try:
            # Execute the program
            success, result, stdout, stderr = self.sandbox.execute_code(
                program, function_name, [input_data]
            )

            execution_time = time.time() - start_time
            metadata.update({
                "execution_time": execution_time,
                "stdout": stdout,
                "stderr": stderr,
            })

            if success:
                self.execution_stats["successful_executions"] += 1
                logger.debug(f"Program executed successfully in {execution_time:.3f}s")
                return True, result, metadata
            else:
                self.execution_stats["failed_executions"] += 1
                
                # Classify error type
                if "timed out" in stderr.lower():
                    self.execution_stats["timeout_errors"] += 1
                    metadata["error_type"] = "timeout"
                elif "syntaxerror" in stderr.lower():
                    self.execution_stats["syntax_errors"] += 1
                    metadata["error_type"] = "syntax"
                else:
                    metadata["error_type"] = "runtime"

                logger.debug(f"Program execution failed: {stderr}")
                return False, None, metadata

        except Exception as e:
            self.execution_stats["failed_executions"] += 1
            metadata.update({
                "execution_time": time.time() - start_time,
                "stderr": str(e),
                "error_type": "executor_error",
            })
            logger.error(f"Executor error: {str(e)}")
            return False, None, metadata

    def batch_execute(
        self,
        program: str,
        inputs: List[Any],
        function_name: str = "main"
    ) -> List[Tuple[bool, Any, Dict[str, Any]]]:
        """
        Execute a program with multiple inputs.

        Args:
            program: Python program code
            inputs: List of inputs to test
            function_name: Name of the main function

        Returns:
            List of execution results
        """
        results = []
        for input_data in inputs:
            result = self.execute_program(program, input_data, function_name)
            results.append(result)
        return results

    def validate_program_io_pairs(
        self,
        program: str,
        io_pairs: List[Tuple[Any, Any]],
        function_name: str = "main"
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        Validate that a program produces expected outputs for given inputs.

        Args:
            program: Python program code
            io_pairs: List of (input, expected_output) pairs
            function_name: Name of the main function

        Returns:
            Tuple of (all_correct, validation_results)
        """
        validation_results = {
            "total_pairs": len(io_pairs),
            "correct_pairs": 0,
            "failed_pairs": 0,
            "errors": [],
            "pair_results": [],
        }

        all_correct = True

        for i, (input_data, expected_output) in enumerate(io_pairs):
            success, actual_output, metadata = self.execute_program(
                program, input_data, function_name
            )

            pair_result = {
                "pair_index": i,
                "input": input_data,
                "expected_output": expected_output,
                "actual_output": actual_output,
                "success": success,
                "correct": False,
                "metadata": metadata,
            }

            if success:
                # Check if output matches expected
                if self._outputs_equal(actual_output, expected_output):
                    validation_results["correct_pairs"] += 1
                    pair_result["correct"] = True
                else:
                    all_correct = False
                    error_msg = f"Pair {i}: expected {expected_output}, got {actual_output}"
                    validation_results["errors"].append(error_msg)
            else:
                all_correct = False
                validation_results["failed_pairs"] += 1
                validation_results["errors"].append(f"Pair {i}: execution failed - {metadata.get('stderr', 'Unknown error')}")

            validation_results["pair_results"].append(pair_result)

        return all_correct, validation_results

    def test_program_determinism(
        self,
        program: str,
        test_inputs: List[Any],
        function_name: str = "main",
        num_runs: int = 3
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        Test if a program produces deterministic results.

        Args:
            program: Python program code
            test_inputs: List of inputs to test
            function_name: Name of the main function
            num_runs: Number of runs per input to test

        Returns:
            Tuple of (is_deterministic, test_results)
        """
        test_results = {
            "is_deterministic": True,
            "tested_inputs": len(test_inputs),
            "num_runs": num_runs,
            "inconsistent_inputs": [],
        }

        for input_data in test_inputs:
            results = []
            
            # Run multiple times with same input
            for run in range(num_runs):
                success, output, metadata = self.execute_program(
                    program, input_data, function_name
                )
                
                if not success:
                    test_results["is_deterministic"] = False
                    test_results["inconsistent_inputs"].append({
                        "input": input_data,
                        "reason": f"Execution failed on run {run}",
                        "error": metadata.get("stderr", "Unknown error")
                    })
                    break
                
                results.append(output)

            # Check if all results are identical
            if len(results) == num_runs:
                first_result = results[0]
                for i, result in enumerate(results[1:], 1):
                    if not self._outputs_equal(result, first_result):
                        test_results["is_deterministic"] = False
                        test_results["inconsistent_inputs"].append({
                            "input": input_data,
                            "reason": f"Different outputs on runs",
                            "first_output": first_result,
                            "different_output": result,
                            "run": i
                        })
                        break

        return test_results["is_deterministic"], test_results

    def _outputs_equal(self, output1: Any, output2: Any) -> bool:
        """Check if two outputs are equal."""
        return self.sandbox._outputs_equal(output1, output2)

    def generate_program_triplet(
        self,
        program: str,
        input_data: Any,
        function_name: str = "main"
    ) -> Optional[Tuple[str, Any, Any]]:
        """
        Generate a complete (program, input, output) triplet.

        Args:
            program: Python program code
            input_data: Input to the program
            function_name: Name of the main function

        Returns:
            Tuple of (program, input, output) or None if execution fails
        """
        success, output, metadata = self.execute_program(program, input_data, function_name)
        
        if success:
            return (program, input_data, output)
        else:
            logger.debug(f"Failed to generate triplet: {metadata.get('stderr', 'Unknown error')}")
            return None

    def extract_function_from_code(self, code: str, function_name: str = "solution") -> Optional[str]:
        """
        Extract a specific function from code.

        Args:
            code: Python code containing the function
            function_name: Name of function to extract

        Returns:
            Function code as string or None if not found
        """
        try:
            tree = ast.parse(code)
            
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef) and node.name == function_name:
                    # Get the source code for this function
                    lines = code.split('\n')
                    start_line = node.lineno - 1
                    
                    # Find the end of the function
                    end_line = start_line + 1
                    base_indent = len(lines[start_line]) - len(lines[start_line].lstrip())
                    
                    while end_line < len(lines):
                        line = lines[end_line]
                        if line.strip() == "":
                            end_line += 1
                            continue
                        
                        current_indent = len(line) - len(line.lstrip())
                        if current_indent <= base_indent and line.strip():
                            break
                        
                        end_line += 1
                    
                    function_code = '\n'.join(lines[start_line:end_line])
                    return function_code
                    
            return None
            
        except Exception as e:
            logger.error(f"Error extracting function: {str(e)}")
            return None

    def get_stats(self) -> Dict[str, Any]:
        """Get execution statistics."""
        total = self.execution_stats["total_executions"]
        if total == 0:
            return self.execution_stats

        stats = self.execution_stats.copy()
        stats["success_rate"] = stats["successful_executions"] / total
        stats["failure_rate"] = stats["failed_executions"] / total
        stats["timeout_rate"] = stats["timeout_errors"] / total
        stats["syntax_error_rate"] = stats["syntax_errors"] / total

        return stats

    def reset_stats(self):
        """Reset execution statistics."""
        self.execution_stats = {
            "total_executions": 0,
            "successful_executions": 0,
            "failed_executions": 0,
            "timeout_errors": 0,
            "syntax_errors": 0,
        }