"""Safe code execution sandbox for AZR."""

import ast
import sys
import io
import signal
import time
import multiprocessing
import traceback
from typing import Any, Dict, Optional, Tuple, List
from contextlib import contextmanager, redirect_stdout, redirect_stderr
import threading
import queue

from ..utils import get_logger

logger = get_logger(__name__)


class ExecutionTimeout(Exception):
    """Exception raised when code execution times out."""
    pass


class ExecutionError(Exception):
    """Exception raised when code execution fails."""
    pass


class CodeSandbox:
    """
    Safe code execution sandbox with timeout and memory limits.
    
    This sandbox executes Python code safely by:
    1. Restricting dangerous imports and operations
    2. Setting execution timeouts
    3. Capturing stdout/stderr
    4. Running in isolated namespace
    """

    # Safe built-in functions allowed in execution
    SAFE_BUILTINS = {
        'abs', 'all', 'any', 'bin', 'bool', 'chr', 'dict', 'divmod',
        'enumerate', 'filter', 'float', 'frozenset', 'hash', 'hex',
        'int', 'isinstance', 'len', 'list', 'map', 'max', 'min',
        'oct', 'ord', 'pow', 'range', 'reversed', 'round', 'set',
        'sorted', 'str', 'sum', 'tuple', 'type', 'zip',
    }

    # Dangerous modules that should be blocked
    DANGEROUS_MODULES = {
        'os', 'sys', 'subprocess', 'multiprocessing', 'threading',
        'socket', 'urllib', 'requests', 'http', 'ftplib', 'smtplib',
        'importlib', '__import__', 'eval', 'exec', 'compile',
        'open', 'file', 'input', 'raw_input', 'globals', 'locals',
        'vars', 'dir', 'help', 'reload', 'exit', 'quit',
    }

    def __init__(self, timeout: float = 10.0, max_output_length: int = 10000):
        """
        Initialize the code sandbox.

        Args:
            timeout: Maximum execution time in seconds
            max_output_length: Maximum length of captured output
        """
        self.timeout = timeout
        self.max_output_length = max_output_length

    def execute_code(
        self,
        code: str,
        function_name: str = "main",
        inputs: Optional[List[Any]] = None,
        globals_dict: Optional[Dict[str, Any]] = None,
    ) -> Tuple[bool, Any, str, str]:
        """
        Execute Python code safely.

        Args:
            code: Python code to execute
            function_name: Name of function to call (if exists)
            inputs: List of inputs to pass to function
            globals_dict: Additional globals to include

        Returns:
            Tuple of (success, result, stdout, stderr)
        """
        try:
            # Validate code safety
            if not self._is_code_safe(code):
                return False, None, "", "Code contains unsafe operations"

            # Prepare execution environment
            safe_globals = self._create_safe_globals(globals_dict)
            stdout_capture = io.StringIO()
            stderr_capture = io.StringIO()

            # Execute with timeout using threading
            result_queue = queue.Queue()
            
            def execute_target():
                try:
                    with redirect_stdout(stdout_capture), redirect_stderr(stderr_capture):
                        # Execute the code
                        exec(code, safe_globals)
                        
                        # If function exists, call it with inputs
                        if function_name in safe_globals and callable(safe_globals[function_name]):
                            if inputs:
                                if len(inputs) == 1:
                                    result = safe_globals[function_name](inputs[0])
                                else:
                                    result = safe_globals[function_name](*inputs)
                            else:
                                result = safe_globals[function_name]()
                        else:
                            # No function to call, return None
                            result = None
                        
                        result_queue.put(("success", result, stdout_capture.getvalue(), stderr_capture.getvalue()))
                
                except Exception as e:
                    error_msg = f"{type(e).__name__}: {str(e)}\n{traceback.format_exc()}"
                    result_queue.put(("error", None, stdout_capture.getvalue(), error_msg))

            # Start execution thread
            thread = threading.Thread(target=execute_target)
            thread.daemon = True
            thread.start()
            thread.join(timeout=self.timeout)

            if thread.is_alive():
                # Timeout occurred
                return False, None, "", f"Execution timed out after {self.timeout} seconds"

            # Get result from queue
            if not result_queue.empty():
                status, result, stdout, stderr = result_queue.get()
                
                # Truncate output if too long
                stdout = stdout[:self.max_output_length] if stdout else ""
                stderr = stderr[:self.max_output_length] if stderr else ""
                
                if status == "success":
                    return True, result, stdout, stderr
                else:
                    return False, result, stdout, stderr
            else:
                return False, None, "", "Execution failed to return result"

        except Exception as e:
            return False, None, "", f"Sandbox error: {str(e)}"

    def _is_code_safe(self, code: str) -> bool:
        """
        Check if code is safe to execute.

        Args:
            code: Python code to check

        Returns:
            True if code is safe, False otherwise
        """
        try:
            # Parse code into AST
            tree = ast.parse(code)
        except SyntaxError:
            return False

        # Walk the AST to check for dangerous constructs
        for node in ast.walk(tree):
            # Check for dangerous imports
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name in self.DANGEROUS_MODULES:
                            return False
                elif isinstance(node, ast.ImportFrom):
                    if node.module in self.DANGEROUS_MODULES:
                        return False

            # Check for dangerous function calls
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    if node.func.id in self.DANGEROUS_MODULES:
                        return False

            # Check for dangerous attributes
            if isinstance(node, ast.Attribute):
                dangerous_attrs = {
                    '__import__', '__builtins__', '__globals__', '__locals__',
                    '__code__', '__closure__', '__defaults__', '__dict__'
                }
                if node.attr in dangerous_attrs:
                    return False

            # Check for exec/eval
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id in {'exec', 'eval', 'compile'}:
                    return False

        return True

    def _create_safe_globals(self, additional_globals: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Create a safe globals dictionary for code execution.

        Args:
            additional_globals: Additional safe globals to include

        Returns:
            Safe globals dictionary
        """
        # Start with safe builtins
        safe_globals = {
            '__builtins__': {name: getattr(__builtins__, name) 
                           for name in self.SAFE_BUILTINS 
                           if hasattr(__builtins__, name)}
        }

        # Add common math functions
        import math
        safe_math_functions = {
            'sqrt', 'sin', 'cos', 'tan', 'log', 'log10', 'exp',
            'floor', 'ceil', 'pi', 'e', 'gcd', 'factorial'
        }
        for func_name in safe_math_functions:
            if hasattr(math, func_name):
                safe_globals[func_name] = getattr(math, func_name)

        # Add additional safe globals if provided
        if additional_globals:
            for key, value in additional_globals.items():
                if not key.startswith('_') and key not in self.DANGEROUS_MODULES:
                    safe_globals[key] = value

        return safe_globals

    def test_function_determinism(
        self,
        code: str,
        function_name: str,
        test_inputs: List[Any],
        num_runs: int = 3
    ) -> Tuple[bool, str]:
        """
        Test if a function produces deterministic results.

        Args:
            code: Python code containing the function
            function_name: Name of function to test
            test_inputs: List of inputs to test with
            num_runs: Number of times to run each test

        Returns:
            Tuple of (is_deterministic, error_message)
        """
        try:
            for test_input in test_inputs:
                results = []
                
                for _ in range(num_runs):
                    success, result, stdout, stderr = self.execute_code(
                        code, function_name, [test_input]
                    )
                    
                    if not success:
                        return False, f"Execution failed: {stderr}"
                    
                    results.append((result, stdout))

                # Check if all results are identical
                first_result = results[0]
                for result in results[1:]:
                    if result != first_result:
                        return False, f"Non-deterministic output for input {test_input}"

            return True, ""

        except Exception as e:
            return False, f"Determinism test failed: {str(e)}"

    def validate_task_triplet(
        self,
        program: str,
        input_data: Any,
        expected_output: Any,
        function_name: str = "main"
    ) -> Tuple[bool, str, Any]:
        """
        Validate a complete task triplet (program, input, output).

        Args:
            program: Python program code
            input_data: Input to the program
            expected_output: Expected output
            function_name: Name of main function

        Returns:
            Tuple of (is_valid, error_message, actual_output)
        """
        # Execute the program with the input
        success, actual_output, stdout, stderr = self.execute_code(
            program, function_name, [input_data]
        )

        if not success:
            return False, f"Program execution failed: {stderr}", None

        # Check if actual output matches expected
        if self._outputs_equal(actual_output, expected_output):
            return True, "", actual_output
        else:
            return False, f"Output mismatch: expected {expected_output}, got {actual_output}", actual_output

    def _outputs_equal(self, output1: Any, output2: Any) -> bool:
        """
        Check if two outputs are equal, handling floating point precision.

        Args:
            output1: First output
            output2: Second output

        Returns:
            True if outputs are equal
        """
        try:
            if type(output1) != type(output2):
                return False

            if isinstance(output1, float) and isinstance(output2, float):
                return abs(output1 - output2) < 1e-9

            if isinstance(output1, (list, tuple)):
                if len(output1) != len(output2):
                    return False
                return all(self._outputs_equal(a, b) for a, b in zip(output1, output2))

            if isinstance(output1, dict):
                if set(output1.keys()) != set(output2.keys()):
                    return False
                return all(self._outputs_equal(output1[k], output2[k]) for k in output1.keys())

            return output1 == output2

        except Exception:
            return False

    def get_execution_stats(self) -> Dict[str, Any]:
        """Get statistics about the sandbox execution."""
        return {
            "timeout": self.timeout,
            "max_output_length": self.max_output_length,
            "safe_builtins": len(self.SAFE_BUILTINS),
            "dangerous_modules": len(self.DANGEROUS_MODULES),
        }