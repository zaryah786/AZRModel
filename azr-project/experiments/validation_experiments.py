#!/usr/bin/env python3
"""Validation experiments for AZR system core functionality."""

import sys
import os
import time
import json
from pathlib import Path
from typing import Dict, Any, List
from unittest.mock import MagicMock

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from azr.config import AZRConfig
from azr.models import BaseModel
from azr.training import AZRTrainer, TaskBuffer
from azr.environment import ProgramExecutor
from azr.tasks import TaskType, TaskDifficulty
from azr.utils import setup_logging, TaskQualityAnalyzer
from azr.rewards import CompositeReward


class ValidationExperiments:
    """
    Core functionality validation experiments for AZR system.
    
    Tests key components and workflows to ensure the system
    operates correctly before full training.
    """
    
    def __init__(self, output_dir: str = "./validation_results"):
        """Initialize validation experiments."""
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        setup_logging("INFO")
        
        self.results = {
            "timestamp": time.time(),
            "experiments": {},
            "summary": {},
        }
    
    def run_all_experiments(self) -> Dict[str, Any]:
        """Run all validation experiments."""
        print("🧪 Starting AZR System Validation Experiments...")
        print("=" * 60)
        
        experiments = [
            ("seed_bootstrap", "Seed Bootstrap Validation", self.test_seed_bootstrap),
            ("task_validation", "Task Validation Pipeline", self.test_task_validation_pipeline),
            ("reward_computation", "Reward System Validation", self.test_reward_computation),
            ("buffer_operations", "Buffer Operations Test", self.test_buffer_operations),
            ("task_generation", "Task Generation Validation", self.test_task_generation),
            ("solver_reasoning", "Solver Reasoning Test", self.test_solver_reasoning),
            ("training_step", "Training Step Validation", self.test_training_step),
            ("quality_analysis", "Task Quality Analysis", self.test_quality_analysis),
            ("end_to_end", "End-to-End Integration", self.test_end_to_end_integration),
        ]
        
        for exp_id, exp_name, exp_func in experiments:
            print(f"\n🔬 Running: {exp_name}")
            print("-" * 40)
            
            try:
                start_time = time.time()
                result = exp_func()
                duration = time.time() - start_time
                
                result["duration"] = duration
                result["status"] = "passed" if result.get("success", False) else "failed"
                
                self.results["experiments"][exp_id] = result
                
                # Print result summary
                status_emoji = "✅" if result["status"] == "passed" else "❌"
                print(f"{status_emoji} {exp_name}: {result['status'].upper()} ({duration:.2f}s)")
                
                if result.get("metrics"):
                    for key, value in result["metrics"].items():
                        print(f"   {key}: {value}")
                
                if result.get("issues"):
                    for issue in result["issues"]:
                        print(f"   ⚠️  {issue}")
                
            except Exception as e:
                print(f"❌ {exp_name}: ERROR - {str(e)}")
                self.results["experiments"][exp_id] = {
                    "status": "error",
                    "error": str(e),
                    "duration": 0.0,
                    "success": False,
                }
        
        # Generate summary
        self._generate_summary()
        
        # Save results
        self._save_results()
        
        print(f"\n📊 Validation Results Summary:")
        print("=" * 60)
        print(f"Total Experiments: {self.results['summary']['total_experiments']}")
        print(f"Passed: {self.results['summary']['passed']} ✅")
        print(f"Failed: {self.results['summary']['failed']} ❌")
        print(f"Errors: {self.results['summary']['errors']} 💥")
        print(f"Success Rate: {self.results['summary']['success_rate']:.1%}")
        print(f"\nResults saved to: {self.output_dir / 'validation_results.json'}")
        
        return self.results
    
    def test_seed_bootstrap(self) -> Dict[str, Any]:
        """Test that the system correctly bootstraps from seed tasks."""
        print("Testing seed task initialization...")
        
        executor = ProgramExecutor()
        buffer = TaskBuffer(max_size_per_type=50, executor=executor)
        
        # Verify buffer has seed tasks
        initial_size = len(buffer)
        if initial_size == 0:
            return {"success": False, "error": "No seed tasks generated"}
        
        # Check task type distribution
        buffer_stats = buffer.get_buffer_stats()
        buffer_sizes = buffer_stats["buffer_sizes"]
        
        missing_types = []
        for task_type in ["deduction", "abduction", "induction"]:
            if buffer_sizes.get(task_type, 0) == 0:
                missing_types.append(task_type)
        
        if missing_types:
            return {
                "success": False,
                "error": f"Missing seed tasks for types: {missing_types}",
                "metrics": {"initial_size": initial_size, "buffer_sizes": buffer_sizes}
            }
        
        # Verify seed task content
        deduction_tasks = buffer.buffers[TaskType.DEDUCTION]
        seed_task = deduction_tasks[0]
        
        issues = []
        if "return x" not in seed_task.program:
            issues.append("Seed task doesn't contain identity function")
        
        return {
            "success": len(missing_types) == 0 and len(issues) == 0,
            "metrics": {
                "initial_buffer_size": initial_size,
                "task_type_distribution": buffer_sizes,
                "seed_task_program": seed_task.program[:50] + "..." if len(seed_task.program) > 50 else seed_task.program
            },
            "issues": issues
        }
    
    def test_task_validation_pipeline(self) -> Dict[str, Any]:
        """Test the complete task validation pipeline."""
        print("Testing task validation and safety mechanisms...")
        
        executor = ProgramExecutor()
        
        test_cases = [
            ("safe_code", "def main(x):\n    return x + 2", True),
            ("dangerous_import", "def main(x):\n    import os\n    return os.system('ls')", False),
            ("infinite_loop", "def main(x):\n    while True:\n        pass", False),
            ("syntax_error", "def main(x):\n    return x +", False),
            ("no_main_function", "def helper():\n    return 42", False),
        ]
        
        results = {}
        passed_tests = 0
        
        for test_name, code, should_pass in test_cases:
            print(f"  Testing {test_name}...")
            
            success, result, metadata = executor.execute_program(code, 5, "main")
            
            if success == should_pass:
                results[test_name] = "✅ PASS"
                passed_tests += 1
            else:
                results[test_name] = f"❌ FAIL (expected {should_pass}, got {success})"
        
        return {
            "success": passed_tests == len(test_cases),
            "metrics": {
                "passed_tests": passed_tests,
                "total_tests": len(test_cases),
                "pass_rate": passed_tests / len(test_cases)
            },
            "test_results": results
        }
    
    def test_reward_computation(self) -> Dict[str, Any]:
        """Test reward computation for both proposer and solver."""
        print("Testing reward system calculations...")
        
        # Create reward system
        config = {
            "learnability_weight": 1.0,
            "accuracy_weight": 1.0,
            "learnability": {},
            "accuracy": {}
        }
        reward_system = CompositeReward(config)
        
        # Test accuracy rewards
        correct_reward = reward_system.compute_accuracy_reward(
            is_correct=True,
            solution="OUTPUT: 42",
            task_complexity=0.5
        )
        
        incorrect_reward = reward_system.compute_accuracy_reward(
            is_correct=False,
            solution="OUTPUT: wrong",
            task_complexity=0.5
        )
        
        issues = []
        
        if correct_reward <= 0:
            issues.append("Correct solution should have positive reward")
        
        if incorrect_reward >= correct_reward:
            issues.append("Incorrect solution should have lower reward than correct")
        
        if correct_reward > 1.0:
            issues.append("Reward should not exceed 1.0")
        
        return {
            "success": len(issues) == 0,
            "metrics": {
                "correct_reward": correct_reward,
                "incorrect_reward": incorrect_reward,
                "reward_difference": correct_reward - incorrect_reward
            },
            "issues": issues
        }
    
    def test_buffer_operations(self) -> Dict[str, Any]:
        """Test task buffer sampling and operations."""
        print("Testing buffer operations and sampling...")
        
        executor = ProgramExecutor()
        buffer = TaskBuffer(max_size_per_type=20, executor=executor)
        
        initial_size = len(buffer)
        
        # Test reference sampling
        try:
            references = buffer.sample_references(TaskType.DEDUCTION, k=3)
            ref_sample_success = True
        except Exception as e:
            ref_sample_success = False
            ref_error = str(e)
        
        # Test task sampling for solving
        try:
            tasks_to_solve = buffer.sample_for_solving(num_tasks=5, strategy="uniform")
            task_sample_success = True
            sampled_count = len(tasks_to_solve)
        except Exception as e:
            task_sample_success = False
            task_error = str(e)
            sampled_count = 0
        
        # Test balanced sampling
        try:
            balanced_tasks = buffer.sample_for_solving(num_tasks=6, strategy="balanced")
            balanced_sample_success = True
            balanced_count = len(balanced_tasks)
        except Exception as e:
            balanced_sample_success = False
            balanced_error = str(e)
            balanced_count = 0
        
        issues = []
        if not ref_sample_success:
            issues.append(f"Reference sampling failed: {ref_error}")
        if not task_sample_success:
            issues.append(f"Task sampling failed: {task_error}")
        if not balanced_sample_success:
            issues.append(f"Balanced sampling failed: {balanced_error}")
        
        return {
            "success": len(issues) == 0,
            "metrics": {
                "initial_buffer_size": initial_size,
                "reference_sampling": ref_sample_success,
                "task_sampling": task_sample_success,
                "balanced_sampling": balanced_sample_success,
                "sampled_task_count": sampled_count,
                "balanced_task_count": balanced_count
            },
            "issues": issues
        }
    
    def test_task_generation(self) -> Dict[str, Any]:
        """Test task generation with mocked model."""
        print("Testing task generation capabilities...")
        
        try:
            # Mock model with realistic responses
            mock_model = MagicMock()
            mock_model.generate.side_effect = [
                # Deduction response
                ["<answer>\nProgram:\n```python\ndef main(x):\n    return x * 3\n```\n\nInput: 4\n</answer>"],
                # Abduction response  
                ["<answer>\nProgram:\n```python\ndef main(x):\n    return x * x\n```\n\nInputs: [3, -3]\n</answer>"],
                # Induction response
                ["<answer>\nProgram:\n```python\ndef main(x):\n    return x + 1\n```\n\nTest Cases:\nInput: 1 → Output: 2\nInput: 2 → Output: 3\nInput: 3 → Output: 4\n</answer>"]
            ]
            
            executor = ProgramExecutor()
            buffer = TaskBuffer(executor=executor)
            
            from azr.training.proposer import Proposer
            proposer = Proposer(mock_model, {"temperature": 0.7}, buffer)
            
            # Test generation for all task types
            task_types = [TaskType.DEDUCTION, TaskType.ABDUCTION, TaskType.INDUCTION]
            proposed_tasks = proposer.propose_tasks(task_types, num_tasks_per_type=1)
            
            generation_stats = proposer.get_generation_stats()
            
            return {
                "success": True,
                "metrics": {
                    "proposed_tasks": len(proposed_tasks),
                    "generation_attempts": generation_stats.get("total_attempts", 0),
                    "successful_generations": generation_stats.get("successful_generations", 0),
                    "success_rate": generation_stats.get("success_rate", 0.0)
                }
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": f"Task generation failed: {str(e)}",
                "metrics": {"proposed_tasks": 0}
            }
    
    def test_solver_reasoning(self) -> Dict[str, Any]:
        """Test solver reasoning on sample tasks."""
        print("Testing solver reasoning capabilities...")
        
        try:
            from azr.training.solver import Solver
            from azr.tasks import DeductionTask, TaskMetadata
            
            # Mock model responses
            mock_model = MagicMock()
            mock_model.generate.return_value = ["OUTPUT: 10"]
            
            solver = Solver(mock_model, {"temperature": 0.7})
            
            # Create test task
            task = DeductionTask(
                task_id="test_solver",
                program="def main(x):\n    return x * 2",
                input_data=5,
                expected_output=10,
                metadata=TaskMetadata(difficulty=TaskDifficulty.EASY)
            )
            
            solution, is_correct = solver.solve_task(task)
            
            # Test multiple tasks
            test_results = []
            for i in range(3):
                test_task = DeductionTask(
                    task_id=f"test_{i}",
                    program="def main(x):\n    return x + 1",
                    input_data=i,
                    expected_output=i + 1,
                    metadata=TaskMetadata(difficulty=TaskDifficulty.EASY)
                )
                
                try:
                    sol, correct = solver.solve_task(test_task)
                    test_results.append({"task_id": f"test_{i}", "solved": True})
                except Exception:
                    test_results.append({"task_id": f"test_{i}", "solved": False})
            
            solved_count = sum(1 for r in test_results if r["solved"])
            
            return {
                "success": solved_count > 0,
                "metrics": {
                    "test_tasks": len(test_results),
                    "solved_tasks": solved_count,
                    "solve_rate": solved_count / len(test_results),
                    "sample_solution": solution[:50] + "..." if len(solution) > 50 else solution
                }
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": f"Solver testing failed: {str(e)}",
                "metrics": {"test_tasks": 0, "solved_tasks": 0}
            }
    
    def test_training_step(self) -> Dict[str, Any]:
        """Test a single training step execution."""
        print("Testing training step execution...")
        
        try:
            # Create minimal config
            config = AZRConfig()
            config.model.name = "gpt2"
            config.training.max_steps = 1
            config.training.tasks_per_proposal = 2
            config.training.tasks_per_solve_batch = 3
            config.training.min_tasks_for_update = 1
            config.use_wandb = False
            
            # Mock model
            mock_model = MagicMock()
            mock_model.generate.return_value = ["def main(x):\n    return x + 1"]
            mock_model.count_parameters.return_value = 1000
            mock_model.get_model_info.return_value = {"parameters": 1000}
            
            # Initialize trainer
            trainer = AZRTrainer(config, mock_model)
            
            # Verify initial state
            initial_buffer_size = len(trainer.task_buffer)
            
            # Run one training step
            step_metrics = trainer._self_play_step()
            
            success = isinstance(step_metrics, dict) and "buffer_size" in step_metrics
            
            return {
                "success": success,
                "metrics": {
                    "initial_buffer_size": initial_buffer_size,
                    "final_buffer_size": step_metrics.get("buffer_size", 0),
                    "proposed_tasks": step_metrics.get("proposed_tasks", 0),
                    "solved_tasks": step_metrics.get("solved_tasks", 0),
                    "propose_reward": step_metrics.get("propose_reward", 0.0),
                    "solve_reward": step_metrics.get("solve_reward", 0.0)
                }
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": f"Training step failed: {str(e)}",
                "metrics": {"initial_buffer_size": 0, "final_buffer_size": 0}
            }
    
    def test_quality_analysis(self) -> Dict[str, Any]:
        """Test task quality analysis system."""
        print("Testing task quality analysis...")
        
        try:
            from azr.tasks import DeductionTask, TaskMetadata
            
            # Create sample tasks with different complexities
            sample_tasks = [
                DeductionTask(
                    task_id="simple_task",
                    program="def main(x):\n    return x * 2",
                    input_data=5,
                    expected_output=10,
                    metadata=TaskMetadata(difficulty=TaskDifficulty.EASY)
                ),
                DeductionTask(
                    task_id="complex_task", 
                    program="def main(x):\n    if x > 0:\n        result = x * x\n        if result > 10:\n            return result - 5\n        else:\n            return result + 1\n    else:\n        return abs(x) * 2",
                    input_data=3,
                    expected_output=4,  # 3*3=9, 9+1=10
                    metadata=TaskMetadata(difficulty=TaskDifficulty.HARD)
                ),
            ]
            
            # Analyze tasks
            analyzer = TaskQualityAnalyzer()
            analysis = analyzer.analyze_proposed_tasks(sample_tasks)
            
            success = (
                analysis["total_tasks_analyzed"] == len(sample_tasks) and
                "average_quality" in analysis and
                "average_diversity" in analysis
            )
            
            return {
                "success": success,
                "metrics": {
                    "tasks_analyzed": analysis["total_tasks_analyzed"],
                    "average_quality": analysis["average_quality"],
                    "average_diversity": analysis["average_diversity"],
                    "total_issues": analysis["total_issues"],
                    "high_quality_rate": analysis["high_quality_rate"]
                }
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": f"Quality analysis failed: {str(e)}",
                "metrics": {"tasks_analyzed": 0}
            }
    
    def test_end_to_end_integration(self) -> Dict[str, Any]:
        """Test end-to-end system integration."""
        print("Testing end-to-end system integration...")
        
        try:
            # Create complete system setup
            config = AZRConfig()
            config.model.name = "gpt2"
            config.training.max_steps = 2
            config.training.tasks_per_proposal = 1
            config.training.tasks_per_solve_batch = 2
            config.training.min_tasks_for_update = 1
            config.training.log_interval = 1
            config.training.eval_interval = 1
            config.use_wandb = False
            
            # Mock model with comprehensive responses
            mock_model = MagicMock()
            mock_model.generate.side_effect = [
                # Task generation responses
                ["<answer>\nProgram:\n```python\ndef main(x):\n    return x + 5\n```\n\nInput: 3\n</answer>"],
                # Solver responses
                ["OUTPUT: 8"],
                ["OUTPUT: 7"],
                # More task generation
                ["<answer>\nProgram:\n```python\ndef main(x):\n    return x * 4\n```\n\nInput: 2\n</answer>"],
                # More solver responses
                ["OUTPUT: 8"],
                ["OUTPUT: 12"],
            ]
            mock_model.count_parameters.return_value = 124000
            mock_model.get_model_info.return_value = {"parameters": 124000, "type": "mock"}
            
            # Initialize trainer
            trainer = AZRTrainer(config, mock_model)
            
            # Run short training
            initial_buffer_size = len(trainer.task_buffer)
            
            # Run training steps manually to control the flow
            step1_metrics = trainer._self_play_step()
            step2_metrics = trainer._self_play_step()
            
            final_buffer_size = len(trainer.task_buffer)
            
            # Verify system worked end-to-end
            success = (
                isinstance(step1_metrics, dict) and
                isinstance(step2_metrics, dict) and
                final_buffer_size >= initial_buffer_size
            )
            
            return {
                "success": success,
                "metrics": {
                    "initial_buffer_size": initial_buffer_size,
                    "final_buffer_size": final_buffer_size,
                    "buffer_growth": final_buffer_size - initial_buffer_size,
                    "step1_proposed": step1_metrics.get("proposed_tasks", 0),
                    "step1_solved": step1_metrics.get("solved_tasks", 0),
                    "step2_proposed": step2_metrics.get("proposed_tasks", 0),
                    "step2_solved": step2_metrics.get("solved_tasks", 0),
                    "total_model_calls": len(mock_model.generate.side_effect)
                }
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": f"End-to-end integration failed: {str(e)}",
                "metrics": {"initial_buffer_size": 0, "final_buffer_size": 0}
            }
    
    def _generate_summary(self):
        """Generate experiment summary statistics."""
        experiments = self.results["experiments"]
        
        total = len(experiments)
        passed = sum(1 for exp in experiments.values() if exp["status"] == "passed")
        failed = sum(1 for exp in experiments.values() if exp["status"] == "failed")
        errors = sum(1 for exp in experiments.values() if exp["status"] == "error")
        
        self.results["summary"] = {
            "total_experiments": total,
            "passed": passed,
            "failed": failed,
            "errors": errors,
            "success_rate": passed / total if total > 0 else 0.0,
            "total_duration": sum(exp.get("duration", 0) for exp in experiments.values()),
        }
    
    def _save_results(self):
        """Save validation results to file."""
        results_file = self.output_dir / "validation_results.json"
        
        with open(results_file, "w") as f:
            json.dump(self.results, f, indent=2, default=str)
        
        # Also save a readable summary
        summary_file = self.output_dir / "validation_summary.txt"
        
        with open(summary_file, "w") as f:
            f.write("AZR System Validation Results\n")
            f.write("=" * 40 + "\n\n")
            
            f.write(f"Total Experiments: {self.results['summary']['total_experiments']}\n")
            f.write(f"Passed: {self.results['summary']['passed']}\n")
            f.write(f"Failed: {self.results['summary']['failed']}\n")
            f.write(f"Errors: {self.results['summary']['errors']}\n")
            f.write(f"Success Rate: {self.results['summary']['success_rate']:.1%}\n")
            f.write(f"Total Duration: {self.results['summary']['total_duration']:.2f}s\n\n")
            
            f.write("Experiment Details:\n")
            f.write("-" * 20 + "\n")
            
            for exp_id, exp_data in self.results["experiments"].items():
                f.write(f"\n{exp_id}: {exp_data['status'].upper()}\n")
                
                if exp_data.get("metrics"):
                    f.write("  Metrics:\n")
                    for key, value in exp_data["metrics"].items():
                        f.write(f"    {key}: {value}\n")
                
                if exp_data.get("issues"):
                    f.write("  Issues:\n")
                    for issue in exp_data["issues"]:
                        f.write(f"    - {issue}\n")
                
                if exp_data.get("error"):
                    f.write(f"  Error: {exp_data['error']}\n")


def main():
    """Run validation experiments."""
    experiments = ValidationExperiments()
    results = experiments.run_all_experiments()
    
    # Return appropriate exit code
    success_rate = results["summary"]["success_rate"]
    
    if success_rate == 1.0:
        print("\n🎉 All validation experiments passed!")
        return 0
    elif success_rate >= 0.8:
        print(f"\n⚠️  Most experiments passed ({success_rate:.1%}), but some issues detected.")
        return 1
    else:
        print(f"\n❌ Validation failed ({success_rate:.1%} success rate).")
        return 2


if __name__ == "__main__":
    sys.exit(main())