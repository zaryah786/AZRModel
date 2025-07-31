"""Task buffer implementation for AZR."""

import json
import random
import time
from typing import Dict, Any, List, Optional, Tuple
from collections import defaultdict, deque
from pathlib import Path

from ..tasks import BaseTask, TaskType, DeductionTask, AbductionTask, InductionTask, TaskDifficulty, TaskMetadata
from ..environment import ProgramExecutor
from ..utils import get_logger

logger = get_logger(__name__)


class TaskBuffer:
    """
    Dynamic buffer for storing and managing tasks during AZR training.
    
    This buffer implements the AZR methodology:
    1. Starts with seed tasks (identity function triplets)
    2. Grows dynamically with valid proposed tasks
    3. Supports reference-based sampling for task generation
    4. Maintains separate buffers for each task type
    """

    def __init__(
        self, 
        max_size_per_type: int = 3000,
        save_path: Optional[str] = None,
        executor: Optional[ProgramExecutor] = None
    ):
        self.max_size_per_type = max_size_per_type
        self.save_path = save_path
        self.executor = executor or ProgramExecutor(timeout=10.0)
        
        # Separate buffers for each task type
        self.buffers: Dict[TaskType, List[BaseTask]] = {
            TaskType.DEDUCTION: [],
            TaskType.ABDUCTION: [],
            TaskType.INDUCTION: [],
        }
        
        # Task metadata and results
        self.task_results: Dict[str, Dict[str, Any]] = {}
        self.completed_tasks: Dict[str, Dict[str, Any]] = {}
        
        # Performance tracking
        self.performance_by_type: Dict[TaskType, deque] = defaultdict(lambda: deque(maxlen=100))
        self.generation_stats = {
            "total_proposed": 0,
            "total_accepted": 0,
            "total_rejected": 0,
            "rejection_reasons": defaultdict(int),
        }
        
        # Initialize with seed tasks
        self._initialize_seed_tasks()

    def _initialize_seed_tasks(self):
        """Initialize buffer with seed tasks (identity function triplets)."""
        logger.info("Initializing task buffers with seed tasks")
        
        # Seed task for deduction: def f(x): return x
        seed_program = "def main(x):\n    return x"
        
        # Create multiple seed deduction tasks
        for i in range(5):
            seed_input = i + 1
            seed_task = DeductionTask(
                task_id=f"seed_deduction_{i}",
                program=seed_program,
                input_data=seed_input,
                expected_output=seed_input,
                description="Identity function seed task",
                metadata=TaskMetadata(
                    difficulty=TaskDifficulty.EASY,
                    tags=["seed", "identity"],
                    created_by="system"
                )
            )
            self.buffers[TaskType.DEDUCTION].append(seed_task)

        # Seed task for abduction
        seed_abduction = AbductionTask(
            task_id="seed_abduction_0",
            program=seed_program,
            expected_output=5,
            valid_inputs=[5],
            description="Identity function abduction seed",
            metadata=TaskMetadata(
                difficulty=TaskDifficulty.EASY,
                tags=["seed", "identity"],
                created_by="system"
            )
        )
        self.buffers[TaskType.ABDUCTION].append(seed_abduction)

        # Seed task for induction
        seed_induction = InductionTask(
            task_id="seed_induction_0",
            input_output_pairs=[(1, 1), (2, 2), (3, 3)],
            program_description="return the input unchanged",
            expected_program=seed_program,
            function_name="main",
            description="Identity function induction seed",
            metadata=TaskMetadata(
                difficulty=TaskDifficulty.EASY,
                tags=["seed", "identity"],
                created_by="system"
            )
        )
        self.buffers[TaskType.INDUCTION].append(seed_induction)

        logger.info(f"Initialized with {sum(len(buf) for buf in self.buffers.values())} seed tasks")

    def add_valid_task(self, task: BaseTask) -> bool:
        """
        Add a valid task to the appropriate buffer.

        Args:
            task: Task to add

        Returns:
            True if task was added, False if buffer is full
        """
        task_type = task.task_type
        buffer = self.buffers[task_type]
        
        if len(buffer) >= self.max_size_per_type:
            # Remove oldest task to make room
            oldest_task = buffer.pop(0)
            logger.debug(f"Removed oldest {task_type.value} task: {oldest_task.task_id}")
        
        buffer.append(task)
        self.generation_stats["total_accepted"] += 1
        
        logger.debug(f"Added {task_type.value} task: {task.task_id} (buffer size: {len(buffer)})")
        return True

    def propose_and_validate_task(
        self,
        program: str,
        inputs: List[Any],
        task_type: TaskType,
        function_name: str = "main"
    ) -> Optional[BaseTask]:
        """
        Propose a new task and validate it before adding to buffer.

        Args:
            program: Python program code
            inputs: List of inputs to test
            task_type: Type of task to create
            function_name: Name of main function

        Returns:
            Created task if valid, None otherwise
        """
        from ..tasks.validator import TaskValidator
        
        self.generation_stats["total_proposed"] += 1
        
        # Validate the proposed task
        validator = TaskValidator(self.executor)
        is_valid, error_msg, outputs = validator.validate_proposed_task(
            program, inputs, function_name
        )
        
        if not is_valid:
            self.generation_stats["total_rejected"] += 1
            self.generation_stats["rejection_reasons"][error_msg] += 1
            logger.debug(f"Rejected {task_type.value} task: {error_msg}")
            return None

        # Create the appropriate task type
        task_id = f"{task_type.value}_{int(time.time())}_{random.randint(1000, 9999)}"
        
        try:
            if task_type == TaskType.DEDUCTION:
                if len(inputs) != 1 or len(outputs) != 1:
                    self.generation_stats["total_rejected"] += 1
                    self.generation_stats["rejection_reasons"]["Invalid input/output count for deduction"] += 1
                    return None
                
                task = DeductionTask(
                    task_id=task_id,
                    program=program,
                    input_data=inputs[0],
                    expected_output=outputs[0],
                    function_name=function_name,
                    metadata=TaskMetadata(
                        difficulty=TaskDifficulty.MEDIUM,
                        created_by="proposer"
                    )
                )
                
            elif task_type == TaskType.ABDUCTION:
                if len(inputs) == 0 or len(outputs) == 0:
                    self.generation_stats["total_rejected"] += 1
                    self.generation_stats["rejection_reasons"]["Invalid input/output count for abduction"] += 1
                    return None
                
                # For abduction, we need multiple inputs that produce the same output
                unique_outputs = set(outputs)
                if len(unique_outputs) != 1:
                    self.generation_stats["total_rejected"] += 1
                    self.generation_stats["rejection_reasons"]["Abduction requires single output"] += 1
                    return None
                
                task = AbductionTask(
                    task_id=task_id,
                    program=program,
                    expected_output=outputs[0],
                    valid_inputs=inputs,
                    function_name=function_name,
                    metadata=TaskMetadata(
                        difficulty=TaskDifficulty.MEDIUM,
                        created_by="proposer"
                    )
                )
                
            elif task_type == TaskType.INDUCTION:
                if len(inputs) != len(outputs) or len(inputs) < 2:
                    self.generation_stats["total_rejected"] += 1
                    self.generation_stats["rejection_reasons"]["Invalid input/output pairs for induction"] += 1
                    return None
                
                io_pairs = list(zip(inputs, outputs))
                task = InductionTask(
                    task_id=task_id,
                    input_output_pairs=io_pairs,
                    program_description="Infer the pattern from the examples",
                    expected_program=program,
                    function_name=function_name,
                    metadata=TaskMetadata(
                        difficulty=TaskDifficulty.MEDIUM,
                        created_by="proposer"
                    )
                )
            
            else:
                self.generation_stats["total_rejected"] += 1
                self.generation_stats["rejection_reasons"]["Unknown task type"] += 1
                return None

            # Add to buffer
            self.add_valid_task(task)
            return task
            
        except Exception as e:
            self.generation_stats["total_rejected"] += 1
            self.generation_stats["rejection_reasons"][f"Task creation error: {str(e)}"] += 1
            logger.error(f"Error creating {task_type.value} task: {str(e)}")
            return None

    def sample_references(self, task_type: TaskType, k: int = 6) -> List[BaseTask]:
        """
        Sample K reference tasks for task generation.

        Args:
            task_type: Type of tasks to sample
            k: Number of references to sample

        Returns:
            List of reference tasks
        """
        buffer = self.buffers[task_type]
        if not buffer:
            return []
        
        # Sample up to k tasks
        sample_size = min(k, len(buffer))
        return random.sample(buffer, sample_size)

    def sample_for_solving(self, num_tasks: int, strategy: str = "uniform") -> List[BaseTask]:
        """
        Sample tasks for solver training.

        Args:
            num_tasks: Number of tasks to sample
            strategy: Sampling strategy

        Returns:
            List of sampled tasks
        """
        all_tasks = []
        for buffer in self.buffers.values():
            all_tasks.extend(buffer)
        
        if not all_tasks:
            return []
        
        if strategy == "uniform":
            sample_size = min(num_tasks, len(all_tasks))
            return random.sample(all_tasks, sample_size)
        
        elif strategy == "balanced":
            # Sample equally from each task type
            tasks_per_type = num_tasks // 3
            remainder = num_tasks % 3
            
            sampled = []
            for i, (task_type, buffer) in enumerate(self.buffers.items()):
                if not buffer:
                    continue
                
                type_sample_size = tasks_per_type + (1 if i < remainder else 0)
                type_sample_size = min(type_sample_size, len(buffer))
                
                if type_sample_size > 0:
                    sampled.extend(random.sample(buffer, type_sample_size))
            
            return sampled
        
        else:
            # Default to uniform
            sample_size = min(num_tasks, len(all_tasks))
            return random.sample(all_tasks, sample_size)

    def update_task_result(self, task_id: str, result: Dict[str, Any]):
        """Update the result for a task."""
        # Find the task in buffers
        task = None
        for buffer in self.buffers.values():
            for t in buffer:
                if t.task_id == task_id:
                    task = t
                    break
            if task:
                break
        
        if not task:
            logger.warning(f"Task {task_id} not found in buffers")
            return
        
        self.task_results[task_id] = result
        
        # Move to completed if we have all required results
        if self._is_task_complete(result):
            self.completed_tasks[task_id] = {
                "task": task,
                "result": result,
                "completion_time": time.time(),
            }
            
            # Update performance tracking
            self.performance_by_type[task.task_type].append(result.get("is_correct", False))

    def get_completed_tasks_with_rewards(self) -> List[Dict[str, Any]]:
        """Get all completed tasks with their results."""
        return list(self.completed_tasks.values())

    def clear_completed_tasks(self):
        """Clear completed tasks from tracking."""
        self.completed_tasks.clear()
        logger.debug("Cleared completed tasks tracking")

    def get_performance_by_type(self, task_type: TaskType) -> float:
        """Get recent performance for a specific task type."""
        if task_type not in self.performance_by_type:
            return 0.5  # Default neutral performance
        
        results = list(self.performance_by_type[task_type])
        if not results:
            return 0.5
        
        return sum(results) / len(results)

    def _is_task_complete(self, result: Dict[str, Any]) -> bool:
        """Check if a task result is complete."""
        required_fields = ["solution", "is_correct"]
        return all(field in result for field in required_fields)

    def get_buffer_stats(self) -> Dict[str, Any]:
        """Get comprehensive buffer statistics."""
        stats = {
            "buffer_sizes": {
                task_type.value: len(buffer) 
                for task_type, buffer in self.buffers.items()
            },
            "total_tasks": sum(len(buffer) for buffer in self.buffers.values()),
            "completed_tasks": len(self.completed_tasks),
            "generation_stats": dict(self.generation_stats),
            "performance_by_type": {
                task_type.value: self.get_performance_by_type(task_type)
                for task_type in TaskType
            },
        }
        
        # Add acceptance rate
        total_proposed = self.generation_stats["total_proposed"]
        if total_proposed > 0:
            stats["acceptance_rate"] = self.generation_stats["total_accepted"] / total_proposed
        else:
            stats["acceptance_rate"] = 0.0
        
        return stats

    def save(self, path: Optional[str] = None):
        """Save buffer to disk."""
        save_path = path or self.save_path
        if not save_path:
            logger.warning("No save path specified for task buffer")
            return
        
        # Convert tasks to serializable format
        data = {
            "buffers": {
                task_type.value: [task.to_dict() for task in buffer]
                for task_type, buffer in self.buffers.items()
            },
            "task_results": self.task_results,
            "completed_tasks": {
                task_id: {
                    "task": task_data["task"].to_dict(),
                    "result": task_data["result"],
                    "completion_time": task_data["completion_time"],
                }
                for task_id, task_data in self.completed_tasks.items()
            },
            "generation_stats": dict(self.generation_stats),
            "performance_by_type": {
                task_type.value: list(performance)
                for task_type, performance in self.performance_by_type.items()
            },
        }
        
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "w") as f:
            json.dump(data, f, indent=2, default=str)
        
        logger.info(f"Task buffer saved to {save_path}")

    def load(self, path: str):
        """Load buffer from disk."""
        try:
            with open(path, "r") as f:
                data = json.load(f)
            
            # Load generation stats
            if "generation_stats" in data:
                self.generation_stats.update(data["generation_stats"])
            
            logger.info(f"Task buffer loaded from {path}")
            
        except FileNotFoundError:
            logger.warning(f"Task buffer file not found: {path}")
        except Exception as e:
            logger.error(f"Error loading task buffer: {str(e)}")

    def __len__(self) -> int:
        """Return total number of tasks in all buffers."""
        return sum(len(buffer) for buffer in self.buffers.values())

    def get_buffer_size(self, task_type: TaskType) -> int:
        """Get size of specific task type buffer."""
        return len(self.buffers[task_type])

    def is_empty(self) -> bool:
        """Check if all buffers are empty."""
        return all(len(buffer) == 0 for buffer in self.buffers.values())

    def reset_stats(self):
        """Reset generation statistics."""
        self.generation_stats = {
            "total_proposed": 0,
            "total_accepted": 0,
            "total_rejected": 0,
            "rejection_reasons": defaultdict(int),
        }
        self.performance_by_type.clear()
        logger.info("Buffer statistics reset")