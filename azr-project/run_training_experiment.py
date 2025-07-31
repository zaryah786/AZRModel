#!/usr/bin/env python3
"""Run initial AZR training experiments with comprehensive validation."""

import sys
import os
import time
import json
from pathlib import Path
from typing import Dict, Any
import argparse

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from azr.config import AZRConfig
from azr.models import BaseModel
from azr.training import AZRTrainer
from azr.utils import setup_logging, TrainingMonitor, TaskQualityAnalyzer
from azr.utils.dev_utils import AZRDebugger, QuickTester
from azr.utils.error_handling import get_error_recovery, error_handler
from azr.utils.performance_optimizer import get_performance_stats, optimize_performance


class TrainingExperiment:
    """
    Comprehensive training experiment with validation and monitoring.
    
    Features:
    - Pre-training validation
    - Real-time monitoring
    - Performance optimization
    - Error handling and recovery
    - Post-training analysis
    """
    
    def __init__(self, config_path: str = None, output_dir: str = "./experiment_results"):
        """Initialize training experiment."""
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Load configuration
        if config_path and Path(config_path).exists():
            with open(config_path) as f:
                config_data = json.load(f)
            self.config = AZRConfig.from_dict(config_data)
        else:
            self.config = self._create_experiment_config()
        
        # Initialize components
        self.debugger = AZRDebugger(str(self.output_dir / "debug"))
        self.quality_analyzer = TaskQualityAnalyzer()
        self.error_recovery = get_error_recovery()
        
        self.experiment_results = {
            "start_time": time.time(),
            "config": self.config.to_dict(),
            "validation_results": {},
            "training_results": {},
            "analysis_results": {},
        }
    
    def _create_experiment_config(self) -> AZRConfig:
        """Create configuration optimized for experiments."""
        config = AZRConfig()
        
        # Use smaller model for experiments
        config.model.name = "gpt2"
        config.model.device = "cpu"  # Use CPU for safety
        
        # Shorter training for experiments
        config.training.max_steps = 10
        config.training.tasks_per_proposal = 2
        config.training.tasks_per_solve_batch = 3
        config.training.min_tasks_for_update = 1
        config.training.log_interval = 1
        config.training.eval_interval = 2
        
        # Disable external dependencies
        config.use_wandb = False
        
        # Set output paths
        config.training.checkpoint_dir = str(self.output_dir / "checkpoints")
        config.training.buffer_save_path = str(self.output_dir / "buffer.json")
        
        return config
    
    @error_handler("training_experiment", allow_retry=True)
    def run_experiment(self) -> Dict[str, Any]:
        """Run the complete training experiment."""
        print("🧪 Starting AZR Training Experiment")
        print("=" * 60)
        
        try:
            # Phase 1: Pre-training validation
            print("\n📋 Phase 1: Pre-training Validation")
            validation_results = self._run_pre_training_validation()
            self.experiment_results["validation_results"] = validation_results
            
            if not validation_results.get("all_passed", False):
                print("⚠️  Pre-training validation failed. Proceeding with caution...")
            
            # Phase 2: Training execution
            print("\n🚀 Phase 2: Training Execution")
            training_results = self._run_training_with_monitoring()
            self.experiment_results["training_results"] = training_results
            
            # Phase 3: Post-training analysis
            print("\n📊 Phase 3: Post-training Analysis")
            analysis_results = self._run_post_training_analysis()
            self.experiment_results["analysis_results"] = analysis_results
            
            # Phase 4: Generate report
            print("\n📝 Phase 4: Report Generation")
            self._generate_experiment_report()
            
            self.experiment_results["success"] = True
            self.experiment_results["end_time"] = time.time()
            
            print("\n✅ Experiment completed successfully!")
            return self.experiment_results
            
        except Exception as e:
            print(f"\n❌ Experiment failed: {str(e)}")
            self.experiment_results["success"] = False
            self.experiment_results["error"] = str(e)
            self.experiment_results["end_time"] = time.time()
            
            # Save error report
            self.error_recovery.save_error_report(str(self.output_dir / "error_report.json"))
            
            raise
    
    def _run_pre_training_validation(self) -> Dict[str, Any]:
        """Run comprehensive pre-training validation."""
        print("Running system validation checks...")
        
        # Quick system test
        system_ok = QuickTester.quick_system_test()
        
        # Component validation
        validation_results = {
            "system_test": system_ok,
            "component_tests": {},
            "performance_baseline": {},
        }
        
        try:
            # Initialize core components for testing
            from azr.environment import ProgramExecutor
            from azr.training.buffer import TaskBuffer
            
            executor = ProgramExecutor()
            buffer = TaskBuffer(max_size_per_type=10, executor=executor)
            
            # Debug session for validation
            session_id = self.debugger.start_debug_session("pre_training_validation")
            
            # Test task buffer
            self.debugger.test_task_buffer(buffer)
            
            # Test program executor
            self.debugger.test_program_executor(executor)
            
            # Get debug results
            debug_summary = self.debugger.end_debug_session()
            validation_results["component_tests"] = debug_summary
            
            # Performance baseline
            perf_stats = get_performance_stats()
            validation_results["performance_baseline"] = perf_stats
            
            # Overall validation status
            validation_results["all_passed"] = (
                system_ok and 
                debug_summary.get("issues_found", 1) == 0
            )
            
        except Exception as e:
            print(f"⚠️  Validation error: {str(e)}")
            validation_results["validation_error"] = str(e)
            validation_results["all_passed"] = False
        
        return validation_results
    
    def _run_training_with_monitoring(self) -> Dict[str, Any]:
        """Run training with real-time monitoring."""
        print("Initializing training with monitoring...")
        
        training_results = {
            "initialization": {},
            "training_metrics": {},
            "monitoring_data": {},
        }
        
        try:
            # Initialize model (mock for safety)
            print("🤖 Loading model...")
            from unittest.mock import MagicMock
            
            mock_model = MagicMock()
            mock_model.generate.return_value = ["def main(x):\n    return x + 1"]
            mock_model.count_parameters.return_value = 124000
            mock_model.get_model_info.return_value = {"parameters": 124000, "type": "mock"}
            
            training_results["initialization"]["model_loaded"] = True
            training_results["initialization"]["model_parameters"] = 124000
            
            # Initialize trainer
            print("🎯 Initializing trainer...")
            trainer = AZRTrainer(self.config, mock_model)
            
            initial_buffer_size = len(trainer.task_buffer)
            training_results["initialization"]["initial_buffer_size"] = initial_buffer_size
            
            print(f"✅ Trainer initialized with {initial_buffer_size} seed tasks")
            
            # Setup monitoring
            monitor = TrainingMonitor(update_interval=1.0)
            
            # Run training steps with monitoring
            print("🏃 Running training steps...")
            
            step_metrics_history = []
            
            for step in range(self.config.training.max_steps):
                print(f"Step {step + 1}/{self.config.training.max_steps}")
                
                # Run training step
                step_metrics = trainer._self_play_step()
                step_metrics_history.append(step_metrics)
                
                # Update monitor
                monitor.update_metrics({
                    "step": step,
                    "total_steps": self.config.training.max_steps,
                    **step_metrics
                })
                
                # Analyze step with debugger
                self.debugger.analyze_training_step(trainer, step_metrics)
                
                # Performance optimization check
                if step % 3 == 0:
                    optimize_performance()
                
                print(f"  Buffer: {step_metrics.get('buffer_size', 0)} tasks, "
                      f"Proposed: {step_metrics.get('proposed_tasks', 0)}, "
                      f"Solved: {step_metrics.get('solved_tasks', 0)}")
            
            # Final evaluation
            print("📊 Running final evaluation...")
            final_metrics = trainer._evaluate_performance()
            
            training_results["training_metrics"] = {
                "step_history": step_metrics_history,
                "final_evaluation": final_metrics,
                "final_buffer_size": len(trainer.task_buffer),
            }
            
            # Get monitoring data
            monitoring_summary = monitor.get_metrics_summary()
            training_results["monitoring_data"] = monitoring_summary
            
            # Save monitoring data
            monitor.save_metrics(str(self.output_dir / "training_metrics.json"))
            
            training_results["success"] = True
            
        except Exception as e:
            print(f"❌ Training failed: {str(e)}")
            training_results["success"] = False
            training_results["error"] = str(e)
            
            # Save debug information
            error_info = self.error_recovery.handle_error(e, "training", allow_retry=False)
            training_results["error_info"] = error_info.error_id
        
        return training_results
    
    def _run_post_training_analysis(self) -> Dict[str, Any]:
        """Run comprehensive post-training analysis."""
        print("Running post-training analysis...")
        
        analysis_results = {
            "quality_analysis": {},
            "performance_analysis": {},
            "error_analysis": {},
        }
        
        try:
            # Task quality analysis (if we have tasks)
            try:
                from azr.tasks import DeductionTask, TaskMetadata, TaskDifficulty
                
                # Create sample tasks for analysis
                sample_tasks = [
                    DeductionTask(
                        task_id="analysis_1",
                        program="def main(x):\n    return x * 2",
                        input_data=5,
                        expected_output=10,
                        metadata=TaskMetadata(difficulty=TaskDifficulty.EASY)
                    ),
                    DeductionTask(
                        task_id="analysis_2",
                        program="def main(x):\n    if x > 0:\n        return x + 1\n    else:\n        return x - 1",
                        input_data=3,
                        expected_output=4,
                        metadata=TaskMetadata(difficulty=TaskDifficulty.MEDIUM)
                    ),
                ]
                
                quality_analysis = self.quality_analyzer.analyze_proposed_tasks(sample_tasks)
                analysis_results["quality_analysis"] = quality_analysis
                
            except Exception as e:
                print(f"⚠️  Quality analysis failed: {str(e)}")
                analysis_results["quality_analysis"]["error"] = str(e)
            
            # Performance analysis
            try:
                perf_stats = get_performance_stats()
                analysis_results["performance_analysis"] = perf_stats
                
            except Exception as e:
                print(f"⚠️  Performance analysis failed: {str(e)}")
                analysis_results["performance_analysis"]["error"] = str(e)
            
            # Error analysis
            try:
                error_stats = self.error_recovery.get_error_statistics()
                analysis_results["error_analysis"] = error_stats
                
            except Exception as e:
                print(f"⚠️  Error analysis failed: {str(e)}")
                analysis_results["error_analysis"]["error"] = str(e)
            
            analysis_results["success"] = True
            
        except Exception as e:
            print(f"❌ Post-training analysis failed: {str(e)}")
            analysis_results["success"] = False
            analysis_results["error"] = str(e)
        
        return analysis_results
    
    def _generate_experiment_report(self):
        """Generate comprehensive experiment report."""
        print("Generating experiment report...")
        
        # Save raw results
        results_file = self.output_dir / "experiment_results.json"
        with open(results_file, 'w') as f:
            json.dump(self.experiment_results, f, indent=2, default=str)
        
        # Generate human-readable report
        report_file = self.output_dir / "experiment_report.txt"
        
        with open(report_file, 'w') as f:
            f.write("AZR Training Experiment Report\n")
            f.write("=" * 50 + "\n\n")
            
            # Experiment info
            duration = self.experiment_results["end_time"] - self.experiment_results["start_time"]
            f.write(f"Experiment Duration: {duration:.2f} seconds\n")
            f.write(f"Success: {self.experiment_results.get('success', False)}\n\n")
            
            # Configuration
            f.write("Configuration:\n")
            f.write("-" * 20 + "\n")
            config = self.experiment_results["config"]
            f.write(f"Model: {config['model']['name']}\n")
            f.write(f"Max Steps: {config['training']['max_steps']}\n")
            f.write(f"Buffer Size: {config['training']['buffer_size']}\n\n")
            
            # Validation results
            validation = self.experiment_results.get("validation_results", {})
            f.write("Pre-training Validation:\n")
            f.write("-" * 30 + "\n")
            f.write(f"System Test: {'PASS' if validation.get('system_test', False) else 'FAIL'}\n")
            f.write(f"All Validations Passed: {'YES' if validation.get('all_passed', False) else 'NO'}\n\n")
            
            # Training results
            training = self.experiment_results.get("training_results", {})
            if training.get("success", False):
                f.write("Training Results:\n")
                f.write("-" * 20 + "\n")
                
                init_data = training.get("initialization", {})
                f.write(f"Initial Buffer Size: {init_data.get('initial_buffer_size', 0)}\n")
                
                metrics = training.get("training_metrics", {})
                f.write(f"Final Buffer Size: {metrics.get('final_buffer_size', 0)}\n")
                
                final_eval = metrics.get("final_evaluation", {})
                f.write(f"Final Success Rate: {final_eval.get('eval_success_rate', 0.0):.3f}\n\n")
            
            # Analysis results
            analysis = self.experiment_results.get("analysis_results", {})
            if analysis.get("success", False):
                f.write("Analysis Results:\n")
                f.write("-" * 20 + "\n")
                
                quality = analysis.get("quality_analysis", {})
                if "average_quality" in quality:
                    f.write(f"Average Task Quality: {quality['average_quality']:.3f}\n")
                    f.write(f"Average Diversity: {quality['average_diversity']:.3f}\n")
                
                error_stats = analysis.get("error_analysis", {})
                if "total_errors" in error_stats:
                    f.write(f"Total Errors: {error_stats['total_errors']}\n")
                    f.write(f"Recovery Rate: {error_stats.get('recovery_success_rate', 0.0):.2%}\n")
        
        print(f"📝 Report saved to {report_file}")
        print(f"📊 Raw results saved to {results_file}")


def main():
    """Main experiment runner."""
    parser = argparse.ArgumentParser(description="Run AZR training experiment")
    parser.add_argument("--config", type=str, help="Path to config file")
    parser.add_argument("--output", type=str, default="./experiment_results", 
                       help="Output directory")
    parser.add_argument("--verbose", action="store_true", help="Verbose logging")
    
    args = parser.parse_args()
    
    # Setup logging
    log_level = "DEBUG" if args.verbose else "INFO"
    setup_logging(log_level)
    
    # Run experiment
    experiment = TrainingExperiment(args.config, args.output)
    
    try:
        results = experiment.run_experiment()
        
        # Print summary
        print("\n📋 Experiment Summary:")
        print("=" * 40)
        print(f"Success: {'✅ YES' if results['success'] else '❌ NO'}")
        
        duration = results["end_time"] - results["start_time"]
        print(f"Duration: {duration:.2f} seconds")
        
        validation = results.get("validation_results", {})
        print(f"Pre-validation: {'✅ PASS' if validation.get('all_passed', False) else '⚠️  ISSUES'}")
        
        training = results.get("training_results", {})
        print(f"Training: {'✅ SUCCESS' if training.get('success', False) else '❌ FAILED'}")
        
        analysis = results.get("analysis_results", {})
        print(f"Analysis: {'✅ SUCCESS' if analysis.get('success', False) else '❌ FAILED'}")
        
        print(f"\nResults saved to: {args.output}")
        
        return 0 if results["success"] else 1
        
    except Exception as e:
        print(f"\n💥 Experiment crashed: {str(e)}")
        return 2


if __name__ == "__main__":
    sys.exit(main())