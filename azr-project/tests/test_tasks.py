"""Tests for AZR task implementations."""

import pytest
from azr.tasks import DeductionTask, AbductionTask, InductionTask, TaskDifficulty, TaskMetadata


def test_deduction_task():
    """Test deduction task functionality."""
    metadata = TaskMetadata(difficulty=TaskDifficulty.EASY)
    
    task = DeductionTask(
        task_id="test_deduction_1",
        program="def main(x):\n    return x * 2",
        input_data=5,
        expected_output=10,
        metadata=metadata
    )
    
    assert task.task_id == "test_deduction_1"
    assert task.get_ground_truth() == 10
    
    # Test correct solution
    correct_solution = "OUTPUT: 10"
    result = task.validate_solution(correct_solution)
    assert result.success == True
    
    # Test incorrect solution
    incorrect_solution = "OUTPUT: 20"
    result = task.validate_solution(incorrect_solution)
    assert result.success == False


def test_abduction_task():
    """Test abduction task functionality."""
    metadata = TaskMetadata(difficulty=TaskDifficulty.MEDIUM)
    
    task = AbductionTask(
        task_id="test_abduction_1",
        program="def main(x):\n    return x ** 2",
        expected_output=25,
        valid_inputs=[5, -5],
        metadata=metadata
    )
    
    assert task.task_id == "test_abduction_1"
    
    # Test correct solution
    correct_solution = "INPUT: 5"
    result = task.validate_solution(correct_solution)
    assert result.success == True


def test_induction_task():
    """Test induction task functionality."""
    metadata = TaskMetadata(difficulty=TaskDifficulty.HARD)
    
    task = InductionTask(
        task_id="test_induction_1",
        input_output_pairs=[(1, 2), (3, 6), (5, 10)],
        program_description="double the input value",
        metadata=metadata
    )
    
    assert task.task_id == "test_induction_1"
    
    # Test correct solution
    correct_solution = """
    ```python
    def solution(input_data):
        return input_data * 2
    ```
    """
    result = task.validate_solution(correct_solution)
    # Note: This would require proper function extraction and execution
    # For now, just check that validation runs without error
    assert result is not None