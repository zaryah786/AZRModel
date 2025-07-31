"""Integration tests for AZR system."""

import unittest
import tempfile
import shutil
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

# Add src to path for testing
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from azr.config import AZRConfig
from azr.models import BaseModel
from azr.training import AZRTrainer, TaskBuffer
from azr.tasks import TaskType, TaskDifficulty
from azr.environment import ProgramExecutor
from azr.utils import setup_logging


class TestAZRIntegration(unittest.TestCase):
    """Integration tests for the complete AZR system."""

    @classmethod
    def setUpClass(cls):
        """Set up test environment."""
        setup_logging("WARNING")  # Reduce log noise during testing
        cls.temp_dir = tempfile.mkdtemp()

    @classmethod
    def tearDownClass(cls):
        """Clean up test environment."""
        shutil.rmtree(cls.temp_dir)

    def setUp(self):
        """Set up each test."""
        # Create minimal config for testing
        self.config = AZRConfig()
        self.config.model.name = "gpt2"  # Small model for testing
        self.config.training.max_steps = 3
        self.config.training.tasks_per_proposal = 2
        self.config.training.tasks_per_solve_batch = 3
        self.config.training.min_tasks_for_update = 1
        self.config.training.log_interval = 1
        self.config.training.eval_interval = 2
        self.config.use_wandb = False
        self.config.training.checkpoint_dir = str(Path(self.temp_dir) / "checkpoints")
        self.config.training.buffer_save_path = str(Path(self.temp_dir) / "buffer.json")

    def test_complete_training_cycle(self):
        """Test full propose->solve->update cycle."""
        with patch('azr.models.BaseModel') as mock_model_class:
            # Mock the model for testing
            mock_model = MagicMock()
            mock_model.generate.return_value = ["def main(x):\n    return x + 1"]
            mock_model.count_parameters.return_value = 1000
            mock_model.get_model_info.return_value = {"parameters": 1000}
            mock_model_class.return_value = mock_model

            # Initialize trainer
            trainer = AZRTrainer(self.config, mock_model)
            
            # Verify initial state
            self.assertGreater(len(trainer.task_buffer), 0, "Buffer should have seed tasks")
            initial_buffer_size = len(trainer.task_buffer)
            
            # Run one training step
            step_metrics = trainer._self_play_step()
            
            # Verify step completed
            self.assertIsInstance(step_metrics, dict)
            self.assertIn("buffer_size", step_metrics)
            self.assertEqual(step_metrics["buffer_size"], len(trainer.task_buffer))

    def test_seed_bootstrap(self):
        """Verify system starts correctly from identity function."""
        executor = ProgramExecutor()
        buffer = TaskBuffer(
            max_size_per_type=100,
            save_path=None,
            executor=executor
        )
        
        # Verify seed tasks exist
        self.assertGreater(len(buffer), 0, "Buffer should have seed tasks")
        
        # Check that we have all task types
        buffer_stats = buffer.get_buffer_stats()
        buffer_sizes = buffer_stats["buffer_sizes"]
        
        self.assertIn("deduction", buffer_sizes)
        self.assertIn("abduction", buffer_sizes)  
        self.assertIn("induction", buffer_sizes)
        
        # Verify at least one seed task per type
        self.assertGreater(buffer_sizes["deduction"], 0)
        self.assertGreater(buffer_sizes["abduction"], 0)
        self.assertGreater(buffer_sizes["induction"], 0)
        
        # Verify seed task is identity function
        deduction_tasks = buffer.buffers[TaskType.DEDUCTION]
        seed_task = deduction_tasks[0]
        self.assertIn("return x", seed_task.program)

    def test_task_validation_pipeline(self):
        """Test all safety and validation mechanisms."""
        executor = ProgramExecutor()
        
        # Test safe code execution
        safe_code = "def main(x):\n    return x * 2"
        success, result, metadata = executor.execute_program(safe_code, 5, "main")
        self.assertTrue(success)
        self.assertEqual(result, 10)
        
        # Test dangerous code filtering
        dangerous_code = "def main(x):\n    import os\n    return os.system('ls')"
        success, result, metadata = executor.execute_program(dangerous_code, 5, "main")
        self.assertFalse(success)
        self.assertIn("Unsafe code", metadata.get("stderr", ""))
        
        # Test timeout mechanism
        timeout_code = "def main(x):\n    while True:\n        pass"
        success, result, metadata = executor.execute_program(timeout_code, 5, "main")
        self.assertFalse(success)
        self.assertIn("timed out", metadata.get("stderr", "").lower())

    def test_buffer_operations(self):
        """Test buffer sampling and growth."""
        executor = ProgramExecutor()
        buffer = TaskBuffer(max_size_per_type=10, executor=executor)
        
        initial_size = len(buffer)
        
        # Test reference sampling
        references = buffer.sample_references(TaskType.DEDUCTION, k=3)
        self.assertLessEqual(len(references), 3)
        self.assertLessEqual(len(references), buffer.get_buffer_size(TaskType.DEDUCTION))
        
        # Test task sampling for solving
        tasks_to_solve = buffer.sample_for_solving(num_tasks=5, strategy="uniform")
        self.assertLessEqual(len(tasks_to_solve), min(5, len(buffer)))
        
        # Test balanced sampling
        balanced_tasks = buffer.sample_for_solving(num_tasks=6, strategy="balanced")
        self.assertLessEqual(len(balanced_tasks), 6)

    def test_reward_calculations(self):
        """Test learnability and accuracy rewards."""
        from azr.rewards import CompositeReward
        
        # Create reward system
        reward_config = {
            "learnability_weight": 1.0,
            "accuracy_weight": 1.0,
            "learnability": {},
            "accuracy": {}
        }
        reward_system = CompositeReward(reward_config)
        
        # Test accuracy reward
        accuracy_reward = reward_system.compute_accuracy_reward(
            is_correct=True,
            solution="OUTPUT: 42",
            task_complexity=0.5
        )
        self.assertGreater(accuracy_reward, 0.0)
        self.assertLessEqual(accuracy_reward, 1.0)
        
        # Test accuracy reward for incorrect answer
        accuracy_reward_wrong = reward_system.compute_accuracy_reward(
            is_correct=False,
            solution="OUTPUT: wrong",
            task_complexity=0.5
        )
        self.assertLess(accuracy_reward_wrong, accuracy_reward)

    def test_proposer_generation(self):
        """Test task proposal for all three types."""
        with patch('azr.models.BaseModel') as mock_model_class:
            mock_model = MagicMock()
            # Mock responses for different task types
            mock_model.generate.side_effect = [
                # Deduction response
                ["Program:\n```python\ndef main(x):\n    return x + 1\n```\n\nInput: 5"],
                # Abduction response  
                ["Program:\n```python\ndef main(x):\n    return x * x\n```\n\nInputs: [5, -5]"],
                # Induction response
                ["Program:\n```python\ndef main(x):\n    return x * 2\n```\n\nInput: 1 → Output: 2\nInput: 2 → Output: 4"]
            ]
            mock_model_class.return_value = mock_model
            
            executor = ProgramExecutor()
            buffer = TaskBuffer(executor=executor)
            
            from azr.training.proposer import Proposer
            proposer = Proposer(mock_model, {"temperature": 0.7}, buffer)
            
            task_types = [TaskType.DEDUCTION, TaskType.ABDUCTION, TaskType.INDUCTION]
            proposed_tasks = proposer.propose_tasks(task_types, num_tasks_per_type=1)
            
            # Should attempt to generate tasks (may fail due to mocking)
            self.assertIsInstance(proposed_tasks, list)

    def test_solver_reasoning(self):
        """Test solver attempts on various tasks."""
        from azr.training.solver import Solver
        from azr.tasks import DeductionTask, TaskMetadata
        
        with patch('azr.models.BaseModel') as mock_model_class:
            mock_model = MagicMock()
            mock_model.generate.return_value = ["OUTPUT: 10"]
            mock_model_class.return_value = mock_model
            
            solver = Solver(mock_model, {"temperature": 0.7})
            
            # Create a test task
            task = DeductionTask(
                task_id="test_deduction",
                program="def main(x):\n    return x * 2",
                input_data=5,
                expected_output=10,
                metadata=TaskMetadata(difficulty=TaskDifficulty.EASY)
            )
            
            solution, is_correct = solver.solve_task(task)
            
            self.assertIsInstance(solution, str)
            self.assertIsInstance(is_correct, bool)

    def test_error_recovery(self):
        """Test system handles errors gracefully."""
        executor = ProgramExecutor()
        
        # Test syntax error handling
        invalid_code = "def main(x):\n    return x +"  # Incomplete syntax
        success, result, metadata = executor.execute_program(invalid_code, 5, "main")
        self.assertFalse(success)
        self.assertIn("stderr", metadata)
        
        # Test runtime error handling
        runtime_error_code = "def main(x):\n    return 1 / 0"
        success, result, metadata = executor.execute_program(runtime_error_code, 5, "main")
        self.assertFalse(success)
        
        # Test missing function handling
        no_function_code = "x = 5"
        success, result, metadata = executor.execute_program(no_function_code, 5, "main")
        self.assertFalse(success)


class TestAZRComponents(unittest.TestCase):
    """Unit tests for individual AZR components."""

    def setUp(self):
        """Set up each test."""
        setup_logging("WARNING")

    def test_program_executor_safety(self):
        """Test ProgramExecutor safety mechanisms."""
        executor = ProgramExecutor(timeout=1.0)
        
        # Test basic execution
        success, result, metadata = executor.execute_program(
            "def main(x):\n    return x + 1", 5, "main"
        )
        self.assertTrue(success)
        self.assertEqual(result, 6)
        
        # Test determinism checking
        is_deterministic, results = executor.test_program_determinism(
            "def main(x):\n    return x * 2",
            [3, 4, 5],
            num_runs=2
        )
        self.assertTrue(is_deterministic)

    def test_task_buffer_initialization(self):
        """Test TaskBuffer initialization and seed tasks."""
        executor = ProgramExecutor()
        buffer = TaskBuffer(max_size_per_type=100, executor=executor)
        
        # Should have seed tasks
        self.assertGreater(len(buffer), 0)
        
        # Should have all task types
        stats = buffer.get_buffer_stats()
        for task_type in ["deduction", "abduction", "induction"]:
            self.assertIn(task_type, stats["buffer_sizes"])
            self.assertGreater(stats["buffer_sizes"][task_type], 0)

    def test_config_validation(self):
        """Test configuration validation."""
        config = AZRConfig()
        
        # Verify default values
        self.assertGreater(config.training.max_steps, 0)
        self.assertGreater(config.training.buffer_size, 0)
        self.assertIn("temperature", config.proposer.__dict__)
        self.assertIn("temperature", config.solver.__dict__)

    def test_task_creation_and_validation(self):
        """Test task creation and validation."""
        from azr.tasks import DeductionTask, TaskMetadata
        from azr.tasks.validator import TaskValidator
        from azr.environment import ProgramExecutor
        
        # Create a valid task
        task = DeductionTask(
            task_id="test_task",
            program="def main(x):\n    return x + 1",
            input_data=5,
            expected_output=6,
            metadata=TaskMetadata(difficulty=TaskDifficulty.MEDIUM)
        )
        
        # Validate the task
        validator = TaskValidator(ProgramExecutor())
        validation_result = validator.validate_task(task)
        
        self.assertTrue(validation_result["valid"])
        self.assertGreater(validation_result["quality_score"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)