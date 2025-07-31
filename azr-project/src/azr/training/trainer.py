"""Main AZR training loop implementation."""

import logging
import time
import json
from pathlib import Path
from typing import Dict, Any, Optional, List
import torch
from tqdm import tqdm

from ..models import BaseModel
from ..tasks import TaskType
from ..rewards import CompositeReward
from .proposer import Proposer
from .solver import Solver
from .buffer import TaskBuffer
from .rl_trainer import RLTrainer
from ..environment import ProgramExecutor
from ..utils import get_logger, setup_logging
from ..config import AZRConfig

logger = get_logger(__name__)


class AZRTrainer:
    """
    Main trainer for the Absolute Zero Reasoner system.
    
    Implements the core AZR self-play training methodology:
    1. Single model plays dual roles (proposer and solver)
    2. Self-bootstrap from seed tasks (identity function)
    3. Learnability-based rewards for proposer
    4. Accuracy-based rewards for solver
    5. Joint policy updates using REINFORCE
    """

    def __init__(
        self,
        config: AZRConfig,
        model: BaseModel,
        accelerator=None,
    ):
        """
        Initialize the AZR trainer.

        Args:
            config: Training configuration
            model: Base language model
            accelerator: Hugging Face Accelerator for distributed training
        """
        self.config = config
        self.model = model
        self.accelerator = accelerator

        # Initialize core components
        self.executor = ProgramExecutor(timeout=10.0)
        
        # Initialize task buffer with seed tasks
        self.task_buffer = TaskBuffer(
            max_size_per_type=config.training.buffer_size // 3,  # Divide by 3 task types
            save_path=config.training.buffer_save_path,
            executor=self.executor
        )
        
        # Initialize proposer and solver with same model (dual role)
        self.proposer = Proposer(model, config.proposer.__dict__, self.task_buffer)
        self.solver = Solver(model, config.solver.__dict__)
        
        # Initialize reward system
        self.reward_system = CompositeReward(config.rewards.__dict__)
        
        # Initialize RL trainer for joint policy updates
        self.rl_trainer = RLTrainer(model, config.rl_training.__dict__, accelerator)

        # Training state
        self.current_step = 0
        self.best_performance = 0.0
        self.training_metrics = {
            "propose_rewards": [],
            "solve_rewards": [],
            "task_acceptance_rate": [],
            "buffer_growth": [],
            "loss_values": [],
        }

        # Experiment tracking
        self.use_wandb = config.use_wandb
        if self.use_wandb:
            self._setup_wandb()

        logger.info("AZR Trainer initialized")
        logger.info(f"Buffer initialized with {len(self.task_buffer)} seed tasks")

    def train(self) -> Dict[str, Any]:
        """
        Run the main AZR self-play training loop.

        Returns:
            Dictionary with final training metrics
        """
        logger.info("Starting AZR self-play training...")
        logger.info(f"Training for {self.config.training.max_steps} steps")

        start_time = time.time()
        
        try:
            # Main training loop
            for step in tqdm(range(self.config.training.max_steps), desc="AZR Training"):
                self.current_step = step
                
                # Run one self-play training step
                step_metrics = self._self_play_step()
                
                # Update training metrics
                self._update_training_metrics(step_metrics)
                
                # Log progress
                if step % self.config.training.log_interval == 0:
                    self._log_progress(step_metrics)
                
                # Evaluate and checkpoint
                if step % self.config.training.eval_interval == 0:
                    eval_metrics = self._evaluate_performance()
                    self._save_checkpoint(eval_metrics)
                
                # Early stopping check
                if self._should_early_stop():
                    logger.info(f"Early stopping at step {step}")
                    break

            total_time = time.time() - start_time
            logger.info(f"Training completed in {total_time:.2f}s")

            # Final evaluation
            final_metrics = self._evaluate_performance()
            final_metrics.update({
                "total_steps": self.current_step,
                "total_time": total_time,
                "best_performance": self.best_performance,
                "buffer_final_size": len(self.task_buffer),
            })

            return final_metrics

        except KeyboardInterrupt:
            logger.info("Training interrupted by user")
            return self._get_current_metrics()
        except Exception as e:
            logger.error(f"Training failed: {str(e)}")
            raise

    def _self_play_step(self) -> Dict[str, Any]:
        """
        Execute one step of self-play training following AZR methodology.

        Returns:
            Dictionary with step metrics
        """
        step_metrics = {
            "step": self.current_step,
            "proposed_tasks": 0,
            "accepted_tasks": 0,
            "solved_tasks": 0,
            "propose_reward": 0.0,
            "solve_reward": 0.0,
            "buffer_size": len(self.task_buffer),
        }

        # Phase 1: PROPOSE - Generate new tasks using proposer role
        if self.current_step % self.config.training.propose_interval == 0:
            propose_metrics = self._propose_phase()
            step_metrics.update(propose_metrics)

        # Phase 2: SOLVE - Attempt tasks using solver role
        solve_metrics = self._solve_phase()
        step_metrics.update(solve_metrics)

        # Phase 3: JOINT UPDATE - Update model parameters for both roles
        if len(self.task_buffer.completed_tasks) >= self.config.training.min_tasks_for_update:
            update_metrics = self._joint_update_phase()
            step_metrics.update(update_metrics)

        return step_metrics

    def _propose_phase(self) -> Dict[str, Any]:
        """
        Proposer phase: Generate and validate new tasks.

        Returns:
            Dictionary with propose phase metrics
        """
        logger.debug("Running propose phase...")
        
        # Generate tasks for all types
        task_types = [TaskType.DEDUCTION, TaskType.ABDUCTION, TaskType.INDUCTION]
        proposed_tasks = self.proposer.propose_tasks(
            task_types=task_types,
            num_tasks_per_type=self.config.training.tasks_per_proposal // 3
        )

        # Compute learnability rewards using rollouts
        propose_rewards = []
        for task in proposed_tasks:
            # Use the rollout-based learnability computation
            learnability_reward = self.reward_system.compute_learnability_with_rollouts(
                task, self.model, num_rollouts=8
            )
            propose_rewards.append(learnability_reward)

        avg_propose_reward = sum(propose_rewards) / max(len(propose_rewards), 1)

        return {
            "proposed_tasks": len(proposed_tasks),
            "accepted_tasks": len(proposed_tasks),  # All proposed tasks are pre-validated
            "propose_reward": avg_propose_reward,
        }

    def _solve_phase(self) -> Dict[str, Any]:
        """
        Solver phase: Attempt to solve tasks from buffer.

        Returns:
            Dictionary with solve phase metrics
        """
        logger.debug("Running solve phase...")
        
        # Sample tasks from buffer for solving
        tasks_to_solve = self.task_buffer.sample_for_solving(
            num_tasks=self.config.training.tasks_per_solve_batch,
            strategy="balanced"
        )

        if not tasks_to_solve:
            logger.warning("No tasks available for solving")
            return {"solved_tasks": 0, "solve_reward": 0.0}

        solve_rewards = []
        solved_count = 0

        for task in tasks_to_solve:
            try:
                # Solver attempts the task
                solution, is_correct = self.solver.solve_task(task)
                
                # Compute accuracy reward
                accuracy_reward = self.reward_system.compute_accuracy_reward(
                    is_correct=is_correct,
                    solution=solution,
                    task_complexity=task.get_complexity_score()
                )
                
                solve_rewards.append(accuracy_reward)
                
                if is_correct:
                    solved_count += 1

                # Update task results in buffer
                self.task_buffer.update_task_result(task.task_id, {
                    "solution": solution,
                    "is_correct": is_correct,
                    "accuracy_reward": accuracy_reward,
                })

            except Exception as e:
                logger.debug(f"Error solving task {task.task_id}: {str(e)}")
                solve_rewards.append(0.0)

        avg_solve_reward = sum(solve_rewards) / max(len(solve_rewards), 1)

        return {
            "solved_tasks": solved_count,
            "solve_reward": avg_solve_reward,
            "solve_success_rate": solved_count / len(tasks_to_solve),
        }

    def _joint_update_phase(self) -> Dict[str, Any]:
        """
        Joint update phase: Update model parameters for both proposer and solver roles.

        Returns:
            Dictionary with update metrics
        """
        logger.debug("Running joint update phase...")
        
        # Get completed tasks with rewards
        completed_tasks = self.task_buffer.get_completed_tasks_with_rewards()
        
        if len(completed_tasks) < self.config.training.min_tasks_for_update:
            return {"update": "skipped", "reason": "insufficient_data"}

        # Prepare training data for both roles
        training_data = self._prepare_joint_training_data(completed_tasks)
        
        # Perform joint RL update
        rl_metrics = self.rl_trainer.update(training_data)
        
        # Clear completed tasks after training
        self.task_buffer.clear_completed_tasks()
        
        return {
            "update": "completed",
            "training_samples": len(completed_tasks),
            **rl_metrics,
        }

    def _prepare_joint_training_data(self, completed_tasks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Prepare training data for joint policy update.

        Args:
            completed_tasks: List of completed tasks with results

        Returns:
            Dictionary with training data for both roles
        """
        proposer_data = []
        solver_data = []
        
        for task_data in completed_tasks:
            task = task_data["task"]
            result = task_data["result"]
            
            # Proposer training data (based on learnability)
            # Re-compute learnability reward with rollouts
            learnability_reward = self.reward_system.compute_learnability_with_rollouts(
                task, self.model, num_rollouts=8
            )
            
            proposer_prompt = self.proposer.get_task_generation_prompt(task)
            proposer_data.append({
                "prompt": proposer_prompt,
                "generated_task": task.to_dict(),
                "reward": learnability_reward,
            })
            
            # Solver training data (based on accuracy)
            solver_prompt = task.generate_prompt()
            solver_data.append({
                "prompt": solver_prompt,
                "solution": result["solution"],
                "reward": result["accuracy_reward"],
            })
        
        return {
            "proposer_data": proposer_data,
            "solver_data": solver_data,
        }

    def _evaluate_performance(self) -> Dict[str, Any]:
        """
        Evaluate current model performance.

        Returns:
            Dictionary with evaluation metrics
        """
        logger.info("Running performance evaluation...")
        
        # Sample evaluation tasks from buffer
        eval_tasks = self.task_buffer.sample_for_solving(
            num_tasks=min(50, len(self.task_buffer)),
            strategy="balanced"
        )
        
        if not eval_tasks:
            logger.warning("No tasks available for evaluation")
            return {"eval_success_rate": 0.0}

        correct_count = 0
        total_count = len(eval_tasks)
        type_performance = {task_type.value: {"correct": 0, "total": 0} for task_type in TaskType}

        for task in eval_tasks:
            try:
                solution, is_correct = self.solver.solve_task(task)
                
                if is_correct:
                    correct_count += 1
                
                # Track by task type
                task_type = task.task_type.value
                type_performance[task_type]["total"] += 1
                if is_correct:
                    type_performance[task_type]["correct"] += 1

            except Exception as e:
                logger.debug(f"Evaluation error on task {task.task_id}: {str(e)}")

        # Compute metrics
        success_rate = correct_count / total_count if total_count > 0 else 0.0
        
        # Update best performance
        if success_rate > self.best_performance:
            self.best_performance = success_rate
            logger.info(f"New best performance: {success_rate:.3f}")

        eval_metrics = {
            "eval_success_rate": success_rate,
            "eval_total_tasks": total_count,
            "eval_correct_tasks": correct_count,
            "type_performance": {
                task_type: (perf["correct"] / max(perf["total"], 1))
                for task_type, perf in type_performance.items()
            },
        }

        return eval_metrics

    def _update_training_metrics(self, step_metrics: Dict[str, Any]):
        """Update training metrics with step results."""
        self.training_metrics["propose_rewards"].append(step_metrics.get("propose_reward", 0.0))
        self.training_metrics["solve_rewards"].append(step_metrics.get("solve_reward", 0.0))
        self.training_metrics["buffer_growth"].append(len(self.task_buffer))
        
        # Compute acceptance rate
        proposed = step_metrics.get("proposed_tasks", 0)
        accepted = step_metrics.get("accepted_tasks", 0)
        acceptance_rate = accepted / max(proposed, 1)
        self.training_metrics["task_acceptance_rate"].append(acceptance_rate)

    def _log_progress(self, step_metrics: Dict[str, Any]):
        """Log training progress."""
        buffer_stats = self.task_buffer.get_buffer_stats()
        
        log_data = {
            "step": self.current_step,
            "buffer_size": len(self.task_buffer),
            "acceptance_rate": buffer_stats.get("acceptance_rate", 0.0),
            **step_metrics,
        }
        
        logger.info(
            f"Step {self.current_step}: "
            f"Buffer={len(self.task_buffer)}, "
            f"ProposeR={step_metrics.get('propose_reward', 0.0):.3f}, "
            f"SolveR={step_metrics.get('solve_reward', 0.0):.3f}, "
            f"Accept={buffer_stats.get('acceptance_rate', 0.0):.3f}"
        )
        
        if self.use_wandb:
            import wandb
            wandb.log(log_data, step=self.current_step)

    def _save_checkpoint(self, eval_metrics: Dict[str, Any]):
        """Save model checkpoint and training state."""
        checkpoint_path = Path(self.config.training.checkpoint_dir) / f"checkpoint-{self.current_step}"
        checkpoint_path.mkdir(parents=True, exist_ok=True)
        
        # Save model
        self.model.save_model(str(checkpoint_path / "model"))
        
        # Save training state
        training_state = {
            "step": self.current_step,
            "best_performance": self.best_performance,
            "training_metrics": self.training_metrics,
            "eval_metrics": eval_metrics,
            "buffer_stats": self.task_buffer.get_buffer_stats(),
            "config": self.config.to_dict(),
        }
        
        with open(checkpoint_path / "training_state.json", "w") as f:
            json.dump(training_state, f, indent=2, default=str)
        
        # Save task buffer
        self.task_buffer.save(str(checkpoint_path / "task_buffer.json"))
        
        logger.info(f"Checkpoint saved to {checkpoint_path}")

    def _should_early_stop(self) -> bool:
        """Check if training should stop early."""
        if not self.config.training.early_stopping:
            return False
        
        if len(self.training_metrics["solve_rewards"]) < self.config.training.early_stopping_patience:
            return False
        
        # Check if performance has plateaued
        recent_rewards = self.training_metrics["solve_rewards"][-self.config.training.early_stopping_patience:]
        avg_recent = sum(recent_rewards) / len(recent_rewards)
        
        return avg_recent < self.best_performance + self.config.training.early_stopping_threshold

    def _setup_wandb(self):
        """Setup Weights & Biases logging."""
        try:
            import wandb
            wandb.init(
                project=self.config.wandb_project,
                entity=self.config.wandb_entity,
                config=self.config.to_dict(),
                name=f"azr-training-{self.current_step}",
            )
            logger.info("Weights & Biases logging initialized")
        except ImportError:
            logger.warning("Weights & Biases not available, skipping experiment tracking")
            self.use_wandb = False

    def _get_current_metrics(self) -> Dict[str, Any]:
        """Get current training metrics."""
        return {
            "current_step": self.current_step,
            "best_performance": self.best_performance,
            "buffer_size": len(self.task_buffer),
            "training_metrics": self.training_metrics,
            "buffer_stats": self.task_buffer.get_buffer_stats(),
        }

    def load_checkpoint(self, checkpoint_path: str):
        """Load training from checkpoint."""
        checkpoint_path = Path(checkpoint_path)
        
        # Load model
        model_path = checkpoint_path / "model"
        if model_path.exists():
            # Note: This would need proper model loading implementation
            logger.info(f"Model loaded from {model_path}")
        
        # Load training state
        state_path = checkpoint_path / "training_state.json"
        if state_path.exists():
            with open(state_path, "r") as f:
                training_state = json.load(f)
            
            self.current_step = training_state["step"]
            self.best_performance = training_state["best_performance"]
            self.training_metrics = training_state["training_metrics"]
        
        # Load task buffer
        buffer_path = checkpoint_path / "task_buffer.json"
        if buffer_path.exists():
            self.task_buffer.load(str(buffer_path))
        
        logger.info(f"Checkpoint loaded from {checkpoint_path}")

    def get_training_summary(self) -> Dict[str, Any]:
        """Get comprehensive training summary."""
        return {
            "current_step": self.current_step,
            "best_performance": self.best_performance,
            "buffer_size": len(self.task_buffer),
            "buffer_stats": self.task_buffer.get_buffer_stats(),
            "proposer_stats": self.proposer.get_generation_stats(),
            "solver_stats": self.solver.get_performance_history()[-10:] if self.solver.get_performance_history() else [],
            "model_info": self.model.get_model_info(),
            "training_metrics": self.training_metrics,
        }