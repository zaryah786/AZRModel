"""Development utilities for debugging and testing AZR system."""

import json
import time
import traceback
from pathlib import Path
from typing import Dict, Any, List, Optional, Callable
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime

from .logging import get_logger

logger = get_logger(__name__)


@dataclass
class DebugSession:
    """Container for debug session information."""
    session_id: str
    start_time: float
    components_tested: List[str]
    issues_found: List[Dict[str, Any]]
    performance_metrics: Dict[str, float]
    log_entries: List[Dict[str, Any]]


class AZRDebugger:
    """
    Debug utilities for AZR system development.
    
    Provides tools for:
    - Component testing and validation
    - Performance profiling
    - Issue tracking and reporting
    - Interactive debugging sessions
    """
    
    def __init__(self, output_dir: str = "./debug_output"):
        """Initialize the debugger."""
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        self.current_session = None
        self.debug_history = []
        
    def start_debug_session(self, session_name: str = None) -> str:
        """Start a new debug session."""
        if session_name is None:
            session_name = f"debug_{int(time.time())}"
        
        session_id = f"{session_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        self.current_session = DebugSession(
            session_id=session_id,
            start_time=time.time(),
            components_tested=[],
            issues_found=[],
            performance_metrics={},
            log_entries=[]
        )
        
        self._log_debug(f"Started debug session: {session_id}")
        return session_id
    
    def end_debug_session(self) -> Dict[str, Any]:
        """End the current debug session and return summary."""
        if not self.current_session:
            logger.warning("No active debug session to end")
            return {}
        
        session_duration = time.time() - self.current_session.start_time
        
        summary = {
            "session_id": self.current_session.session_id,
            "duration": session_duration,
            "components_tested": len(self.current_session.components_tested),
            "issues_found": len(self.current_session.issues_found),
            "performance_metrics": self.current_session.performance_metrics,
            "session_data": self.current_session,
        }
        
        # Save session data
        self._save_debug_session(self.current_session)
        
        self.debug_history.append(self.current_session)
        self.current_session = None
        
        self._log_debug(f"Debug session ended. Duration: {session_duration:.2f}s")
        
        return summary
    
    @contextmanager
    def debug_component(self, component_name: str):
        """Context manager for debugging a specific component."""
        if not self.current_session:
            self.start_debug_session()
        
        self._log_debug(f"Testing component: {component_name}")
        self.current_session.components_tested.append(component_name)
        
        start_time = time.time()
        component_issues = []
        
        try:
            yield self._get_component_debugger(component_name, component_issues)
        except Exception as e:
            issue = {
                "component": component_name,
                "type": "exception",
                "message": str(e),
                "traceback": traceback.format_exc(),
                "timestamp": time.time(),
            }
            component_issues.append(issue)
            self.current_session.issues_found.append(issue)
            self._log_debug(f"Exception in {component_name}: {str(e)}")
            raise
        finally:
            duration = time.time() - start_time
            self.current_session.performance_metrics[f"{component_name}_duration"] = duration
            
            self._log_debug(f"Component {component_name} testing completed in {duration:.3f}s")
            
            if component_issues:
                self._log_debug(f"Found {len(component_issues)} issues in {component_name}")
    
    def _get_component_debugger(self, component_name: str, issues_list: List[Dict[str, Any]]):
        """Get a component-specific debugger."""
        return ComponentDebugger(component_name, issues_list, self._log_debug)
    
    def test_task_buffer(self, buffer):
        """Debug task buffer operations."""
        with self.debug_component("task_buffer") as debugger:
            debugger.test("buffer_initialization", lambda: len(buffer) > 0)
            debugger.test("buffer_stats", lambda: buffer.get_buffer_stats() is not None)
            
            # Test sampling operations
            from ..tasks import TaskType
            
            try:
                refs = buffer.sample_references(TaskType.DEDUCTION, k=3)
                debugger.test("reference_sampling", lambda: isinstance(refs, list))
            except Exception as e:
                debugger.report_issue("reference_sampling_failed", str(e))
            
            try:
                tasks = buffer.sample_for_solving(num_tasks=5, strategy="uniform")
                debugger.test("task_sampling", lambda: isinstance(tasks, list))
            except Exception as e:
                debugger.report_issue("task_sampling_failed", str(e))
    
    def test_program_executor(self, executor):
        """Debug program executor safety and functionality."""
        with self.debug_component("program_executor") as debugger:
            # Test safe code execution
            safe_code = "def main(x):\n    return x + 1"
            success, result, metadata = executor.execute_program(safe_code, 5, "main")
            
            debugger.test("safe_execution", lambda: success and result == 6)
            
            # Test dangerous code filtering
            dangerous_code = "def main(x):\n    import os\n    return os.system('ls')"
            success, result, metadata = executor.execute_program(dangerous_code, 5, "main")
            
            debugger.test("danger_filtering", lambda: not success)
            
            # Test timeout mechanism
            timeout_code = "def main(x):\n    while True:\n        pass"
            success, result, metadata = executor.execute_program(timeout_code, 5, "main")
            
            debugger.test("timeout_handling", lambda: not success)
            
            # Test determinism
            det_code = "def main(x):\n    return x * 2"
            is_det, results = executor.test_program_determinism(det_code, [1, 2, 3], num_runs=3)
            
            debugger.test("determinism_check", lambda: is_det)
    
    def test_task_proposer(self, proposer, num_tasks: int = 3):
        """Debug task proposer generation."""
        with self.debug_component("task_proposer") as debugger:
            from ..tasks import TaskType
            
            # Test task generation for each type
            task_types = [TaskType.DEDUCTION, TaskType.ABDUCTION, TaskType.INDUCTION]
            
            try:
                proposed_tasks = proposer.propose_tasks(task_types, num_tasks_per_type=num_tasks)
                debugger.test("task_generation", lambda: isinstance(proposed_tasks, list))
                debugger.test("task_count", lambda: len(proposed_tasks) <= len(task_types) * num_tasks)
                
                # Check generation stats
                stats = proposer.get_generation_stats()
                debugger.test("generation_stats", lambda: "total_attempts" in stats)
                
                success_rate = stats.get("success_rate", 0.0)
                if success_rate < 0.3:
                    debugger.report_issue("low_success_rate", f"Generation success rate: {success_rate:.2%}")
                
            except Exception as e:
                debugger.report_issue("generation_failed", str(e))
    
    def test_task_solver(self, solver, test_tasks: List = None):
        """Debug task solver reasoning."""
        with self.debug_component("task_solver") as debugger:
            if test_tasks is None:
                # Create simple test tasks
                from ..tasks import DeductionTask, TaskMetadata, TaskDifficulty
                
                test_tasks = [
                    DeductionTask(
                        task_id="debug_test_1",
                        program="def main(x):\n    return x * 2",
                        input_data=5,
                        expected_output=10,
                        metadata=TaskMetadata(difficulty=TaskDifficulty.EASY)
                    ),
                    DeductionTask(
                        task_id="debug_test_2",
                        program="def main(x):\n    return x + 3",
                        input_data=7,
                        expected_output=10,
                        metadata=TaskMetadata(difficulty=TaskDifficulty.EASY)
                    ),
                ]
            
            solved_count = 0
            total_count = len(test_tasks)
            
            for i, task in enumerate(test_tasks):
                try:
                    solution, is_correct = solver.solve_task(task)
                    debugger.test(f"solve_task_{i}", lambda: isinstance(solution, str))
                    
                    if is_correct:
                        solved_count += 1
                    
                except Exception as e:
                    debugger.report_issue(f"solve_error_{i}", str(e))
            
            solve_rate = solved_count / total_count if total_count > 0 else 0.0
            debugger.test("solve_rate", lambda: solve_rate > 0)
            
            if solve_rate < 0.5:
                debugger.report_issue("low_solve_rate", f"Solve rate: {solve_rate:.2%}")
    
    def test_reward_system(self, reward_system):
        """Debug reward computation system."""
        with self.debug_component("reward_system") as debugger:
            # Test accuracy rewards
            correct_reward = reward_system.compute_accuracy_reward(
                is_correct=True, solution="OUTPUT: 42", task_complexity=0.5
            )
            incorrect_reward = reward_system.compute_accuracy_reward(
                is_correct=False, solution="OUTPUT: wrong", task_complexity=0.5
            )
            
            debugger.test("correct_reward_positive", lambda: correct_reward > 0)
            debugger.test("incorrect_reward_lower", lambda: incorrect_reward < correct_reward)
            debugger.test("reward_bounds", lambda: 0 <= correct_reward <= 1.0)
            
            # Test reward consistency
            same_reward = reward_system.compute_accuracy_reward(
                is_correct=True, solution="OUTPUT: 42", task_complexity=0.5
            )
            debugger.test("reward_consistency", lambda: abs(correct_reward - same_reward) < 1e-6)
    
    def analyze_training_step(self, trainer, step_metrics: Dict[str, Any]):
        """Analyze a training step for issues."""
        with self.debug_component("training_step") as debugger:
            # Check step metrics structure
            expected_keys = ["buffer_size", "proposed_tasks", "solved_tasks"]
            for key in expected_keys:
                debugger.test(f"has_{key}", lambda k=key: k in step_metrics)
            
            # Check buffer growth
            buffer_size = step_metrics.get("buffer_size", 0)
            if buffer_size == 0:
                debugger.report_issue("empty_buffer", "Training buffer is empty")
            
            # Check task generation
            proposed = step_metrics.get("proposed_tasks", 0)
            if proposed == 0:
                debugger.report_issue("no_proposals", "No tasks were proposed")
            
            # Check solve attempts
            solved = step_metrics.get("solved_tasks", 0)
            solve_rate = solved / max(buffer_size, 1)
            if solve_rate < 0.1:
                debugger.report_issue("low_solve_rate", f"Very low solve rate: {solve_rate:.2%}")
            
            # Check rewards
            propose_reward = step_metrics.get("propose_reward", 0.0)
            solve_reward = step_metrics.get("solve_reward", 0.0)
            
            if propose_reward == 0.0 and proposed > 0:
                debugger.report_issue("zero_propose_reward", "Propose reward is zero despite proposals")
            
            if solve_reward == 0.0 and solved > 0:
                debugger.report_issue("zero_solve_reward", "Solve reward is zero despite solutions")
    
    def profile_performance(self, func: Callable, *args, **kwargs) -> Dict[str, Any]:
        """Profile the performance of a function."""
        if not self.current_session:
            self.start_debug_session()
        
        func_name = getattr(func, '__name__', str(func))
        
        self._log_debug(f"Profiling function: {func_name}")
        
        start_time = time.time()
        start_memory = self._get_memory_usage()
        
        try:
            result = func(*args, **kwargs)
            success = True
            error = None
        except Exception as e:
            result = None
            success = False
            error = str(e)
        
        end_time = time.time()
        end_memory = self._get_memory_usage()
        
        profile_data = {
            "function": func_name,
            "duration": end_time - start_time,
            "memory_delta": end_memory - start_memory,
            "success": success,
            "error": error,
            "timestamp": start_time,
        }
        
        self.current_session.performance_metrics[f"{func_name}_profile"] = profile_data
        
        self._log_debug(f"Profile complete: {func_name} took {profile_data['duration']:.3f}s")
        
        return profile_data
    
    def _get_memory_usage(self) -> float:
        """Get current memory usage in MB."""
        try:
            import psutil
            process = psutil.Process()
            return process.memory_info().rss / 1024 / 1024  # MB
        except ImportError:
            return 0.0
    
    def _log_debug(self, message: str):
        """Log a debug message."""
        log_entry = {
            "timestamp": time.time(),
            "message": message,
            "level": "DEBUG",
        }
        
        if self.current_session:
            self.current_session.log_entries.append(log_entry)
        
        logger.debug(message)
    
    def _save_debug_session(self, session: DebugSession):
        """Save debug session to file."""
        session_file = self.output_dir / f"{session.session_id}.json"
        
        session_data = {
            "session_id": session.session_id,
            "start_time": session.start_time,
            "duration": time.time() - session.start_time,
            "components_tested": session.components_tested,
            "issues_found": session.issues_found,
            "performance_metrics": session.performance_metrics,
            "log_entries": session.log_entries,
        }
        
        with open(session_file, "w") as f:
            json.dump(session_data, f, indent=2, default=str)
        
        logger.info(f"Debug session saved to {session_file}")
    
    def get_debug_report(self) -> Dict[str, Any]:
        """Get a comprehensive debug report."""
        if not self.debug_history:
            return {"message": "No debug sessions available"}
        
        total_components = sum(len(s.components_tested) for s in self.debug_history)
        total_issues = sum(len(s.issues_found) for s in self.debug_history)
        
        # Issue analysis
        issue_types = {}
        for session in self.debug_history:
            for issue in session.issues_found:
                issue_type = issue.get("type", "unknown")
                issue_types[issue_type] = issue_types.get(issue_type, 0) + 1
        
        return {
            "total_sessions": len(self.debug_history),
            "total_components_tested": total_components,
            "total_issues_found": total_issues,
            "issue_types": issue_types,
            "recent_sessions": [
                {
                    "session_id": s.session_id,
                    "components": len(s.components_tested),
                    "issues": len(s.issues_found),
                    "duration": time.time() - s.start_time if hasattr(s, 'start_time') else 0,
                }
                for s in self.debug_history[-5:]
            ],
        }


class ComponentDebugger:
    """Helper class for debugging individual components."""
    
    def __init__(self, component_name: str, issues_list: List[Dict[str, Any]], log_func: Callable):
        self.component_name = component_name
        self.issues_list = issues_list
        self.log_func = log_func
        self.test_results = {}
    
    def test(self, test_name: str, test_func: Callable) -> bool:
        """Run a test and record the result."""
        try:
            result = test_func()
            success = bool(result)
            self.test_results[test_name] = success
            
            if success:
                self.log_func(f"✅ {self.component_name}.{test_name}: PASS")
            else:
                self.log_func(f"❌ {self.component_name}.{test_name}: FAIL")
                self.report_issue(test_name, f"Test failed: {test_name}")
            
            return success
            
        except Exception as e:
            self.log_func(f"💥 {self.component_name}.{test_name}: ERROR - {str(e)}")
            self.report_issue(test_name, f"Test error: {str(e)}")
            return False
    
    def report_issue(self, issue_type: str, message: str):
        """Report an issue found during testing."""
        issue = {
            "component": self.component_name,
            "type": issue_type,
            "message": message,
            "timestamp": time.time(),
        }
        self.issues_list.append(issue)
        self.log_func(f"⚠️  {self.component_name} issue: {message}")
    
    def get_test_summary(self) -> Dict[str, Any]:
        """Get summary of test results."""
        passed = sum(1 for result in self.test_results.values() if result)
        total = len(self.test_results)
        
        return {
            "component": self.component_name,
            "tests_run": total,
            "tests_passed": passed,
            "tests_failed": total - passed,
            "success_rate": passed / total if total > 0 else 0.0,
            "test_results": self.test_results,
        }


class QuickTester:
    """Quick testing utilities for rapid development."""
    
    @staticmethod
    def quick_buffer_test():
        """Quick test of task buffer functionality."""
        print("🔧 Quick Buffer Test")
        
        try:
            from ..environment import ProgramExecutor
            from ..training.buffer import TaskBuffer
            
            executor = ProgramExecutor()
            buffer = TaskBuffer(max_size_per_type=10, executor=executor)
            
            print(f"✅ Buffer initialized with {len(buffer)} tasks")
            
            stats = buffer.get_buffer_stats()
            print(f"✅ Buffer stats: {stats['buffer_sizes']}")
            
            return True
            
        except Exception as e:
            print(f"❌ Buffer test failed: {str(e)}")
            return False
    
    @staticmethod
    def quick_executor_test():
        """Quick test of program executor."""
        print("🔧 Quick Executor Test")
        
        try:
            from ..environment import ProgramExecutor
            
            executor = ProgramExecutor()
            
            # Test safe execution
            success, result, _ = executor.execute_program(
                "def main(x):\n    return x + 1", 5, "main"
            )
            
            if success and result == 6:
                print("✅ Safe execution works")
            else:
                print(f"❌ Safe execution failed: {result}")
                return False
            
            # Test danger filtering
            success, result, _ = executor.execute_program(
                "def main(x):\n    import os\n    return os.system('ls')", 5, "main"
            )
            
            if not success:
                print("✅ Danger filtering works")
            else:
                print("❌ Danger filtering failed")
                return False
            
            return True
            
        except Exception as e:
            print(f"❌ Executor test failed: {str(e)}")
            return False
    
    @staticmethod
    def quick_system_test():
        """Quick test of overall system."""
        print("🔧 Quick System Test")
        print("-" * 30)
        
        buffer_ok = QuickTester.quick_buffer_test()
        executor_ok = QuickTester.quick_executor_test()
        
        print("-" * 30)
        
        if buffer_ok and executor_ok:
            print("✅ Quick system test PASSED")
            return True
        else:
            print("❌ Quick system test FAILED")
            return False


if __name__ == "__main__":
    # Run quick system test
    QuickTester.quick_system_test()