"""Performance optimizations for efficient AZR training."""

import time
import threading
import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
from typing import Dict, Any, List, Optional, Callable, Tuple
from dataclasses import dataclass
from functools import lru_cache, wraps
import pickle
import hashlib

from .logging import get_logger

logger = get_logger(__name__)


@dataclass
class PerformanceMetrics:
    """Container for performance metrics."""
    execution_time: float
    memory_usage: float
    cpu_utilization: float
    cache_hit_rate: float
    parallel_efficiency: float


class TaskCache:
    """
    Intelligent caching system for task operations.
    
    Caches expensive operations like:
    - Task validation results
    - Program execution results
    - Reward computations
    - Task quality analysis
    """
    
    def __init__(self, max_size: int = 1000, ttl: float = 3600.0):
        """
        Initialize task cache.
        
        Args:
            max_size: Maximum number of cached items
            ttl: Time-to-live for cached items in seconds
        """
        self.max_size = max_size
        self.ttl = ttl
        self.cache = {}
        self.access_times = {}
        self.creation_times = {}
        self.hits = 0
        self.misses = 0
    
    def get(self, key: str) -> Optional[Any]:
        """Get item from cache."""
        current_time = time.time()
        
        if key in self.cache:
            # Check if expired
            if current_time - self.creation_times[key] > self.ttl:
                self._remove_key(key)
                self.misses += 1
                return None
            
            # Update access time and return
            self.access_times[key] = current_time
            self.hits += 1
            return self.cache[key]
        
        self.misses += 1
        return None
    
    def put(self, key: str, value: Any):
        """Put item in cache."""
        current_time = time.time()
        
        # Remove oldest items if at capacity
        if len(self.cache) >= self.max_size and key not in self.cache:
            self._evict_oldest()
        
        self.cache[key] = value
        self.access_times[key] = current_time
        self.creation_times[key] = current_time
    
    def _remove_key(self, key: str):
        """Remove key from all cache structures."""
        self.cache.pop(key, None)
        self.access_times.pop(key, None)
        self.creation_times.pop(key, None)
    
    def _evict_oldest(self):
        """Evict the least recently accessed item."""
        if not self.access_times:
            return
        
        oldest_key = min(self.access_times.keys(), key=lambda k: self.access_times[k])
        self._remove_key(oldest_key)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        total_requests = self.hits + self.misses
        hit_rate = self.hits / total_requests if total_requests > 0 else 0.0
        
        return {
            "size": len(self.cache),
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": hit_rate,
            "max_size": self.max_size,
            "ttl": self.ttl,
        }
    
    def clear(self):
        """Clear all cached items."""
        self.cache.clear()
        self.access_times.clear()
        self.creation_times.clear()
        self.hits = 0
        self.misses = 0


class ParallelTaskProcessor:
    """
    Parallel processing for task-related operations.
    
    Handles:
    - Parallel task validation
    - Concurrent task solving
    - Batch reward computation
    - Parallel task generation
    """
    
    def __init__(self, max_workers: Optional[int] = None, use_processes: bool = False):
        """
        Initialize parallel processor.
        
        Args:
            max_workers: Maximum number of worker threads/processes
            use_processes: Whether to use processes instead of threads
        """
        self.max_workers = max_workers or min(8, mp.cpu_count())
        self.use_processes = use_processes
        
        logger.info(f"Initialized parallel processor with {self.max_workers} workers")
    
    def process_tasks_parallel(
        self,
        tasks: List[Any],
        process_func: Callable,
        batch_size: int = 10
    ) -> List[Any]:
        """
        Process tasks in parallel batches.
        
        Args:
            tasks: List of tasks to process
            process_func: Function to apply to each task
            batch_size: Size of each processing batch
            
        Returns:
            List of processed results
        """
        if not tasks:
            return []
        
        # Split tasks into batches
        batches = [tasks[i:i + batch_size] for i in range(0, len(tasks), batch_size)]
        
        results = []
        executor_class = ProcessPoolExecutor if self.use_processes else ThreadPoolExecutor
        
        with executor_class(max_workers=self.max_workers) as executor:
            # Submit all batches
            future_to_batch = {
                executor.submit(self._process_batch, batch, process_func): batch
                for batch in batches
            }
            
            # Collect results as they complete
            for future in as_completed(future_to_batch):
                try:
                    batch_results = future.result()
                    results.extend(batch_results)
                except Exception as e:
                    logger.error(f"Batch processing failed: {str(e)}")
                    # Add None placeholders for failed batch
                    batch = future_to_batch[future]
                    results.extend([None] * len(batch))
        
        return results
    
    def _process_batch(self, batch: List[Any], process_func: Callable) -> List[Any]:
        """Process a single batch of tasks."""
        return [process_func(task) for task in batch]
    
    def validate_tasks_parallel(self, tasks: List[Any], validator) -> List[bool]:
        """Validate tasks in parallel."""
        def validate_task(task):
            try:
                result = validator.validate_task(task)
                return result.get("valid", False)
            except Exception:
                return False
        
        return self.process_tasks_parallel(tasks, validate_task)
    
    def solve_tasks_parallel(self, tasks: List[Any], solver) -> List[Tuple[str, bool]]:
        """Solve tasks in parallel."""
        def solve_task(task):
            try:
                return solver.solve_task(task)
            except Exception:
                return ("", False)
        
        return self.process_tasks_parallel(tasks, solve_task)
    
    def compute_rewards_parallel(self, task_results: List[Dict], reward_system) -> List[float]:
        """Compute rewards in parallel."""
        def compute_reward(task_result):
            try:
                return reward_system.compute_accuracy_reward(
                    is_correct=task_result["is_correct"],
                    solution=task_result["solution"],
                    task_complexity=task_result.get("complexity", 0.5)
                )
            except Exception:
                return 0.0
        
        return self.process_tasks_parallel(task_results, compute_reward)


class BatchProcessor:
    """
    Efficient batch processing for training operations.
    
    Optimizes:
    - Batch size selection
    - Memory usage
    - GPU utilization
    - I/O operations
    """
    
    def __init__(self, initial_batch_size: int = 32, max_batch_size: int = 128):
        """Initialize batch processor."""
        self.initial_batch_size = initial_batch_size
        self.max_batch_size = max_batch_size
        self.current_batch_size = initial_batch_size
        
        self.processing_times = []
        self.memory_usage = []
        
    def adaptive_batch_size(self, processing_time: float, memory_usage: float) -> int:
        """
        Adaptively adjust batch size based on performance metrics.
        
        Args:
            processing_time: Time taken to process current batch
            memory_usage: Memory used by current batch
            
        Returns:
            Adjusted batch size
        """
        self.processing_times.append(processing_time)
        self.memory_usage.append(memory_usage)
        
        # Keep only recent history
        max_history = 10
        if len(self.processing_times) > max_history:
            self.processing_times = self.processing_times[-max_history:]
            self.memory_usage = self.memory_usage[-max_history:]
        
        if len(self.processing_times) < 3:
            return self.current_batch_size
        
        # Calculate performance trends
        recent_times = self.processing_times[-3:]
        avg_time = sum(recent_times) / len(recent_times)
        
        # Adjust batch size based on performance
        if avg_time < 1.0 and memory_usage < 0.8:  # Fast processing, low memory
            new_size = min(self.max_batch_size, int(self.current_batch_size * 1.2))
        elif avg_time > 5.0 or memory_usage > 0.9:  # Slow processing or high memory
            new_size = max(8, int(self.current_batch_size * 0.8))
        else:
            new_size = self.current_batch_size
        
        self.current_batch_size = new_size
        return new_size
    
    def create_balanced_batches(self, items: List[Any], key_func: Callable) -> List[List[Any]]:
        """
        Create balanced batches based on item characteristics.
        
        Args:
            items: Items to batch
            key_func: Function to extract balancing key from items
            
        Returns:
            List of balanced batches
        """
        if not items:
            return []
        
        # Group items by key
        groups = {}
        for item in items:
            key = key_func(item)
            if key not in groups:
                groups[key] = []
            groups[key].append(item)
        
        # Create balanced batches
        batches = []
        group_lists = list(groups.values())
        
        while any(group_lists):
            batch = []
            
            # Take one item from each group (round-robin)
            for group in group_lists[:]:
                if group and len(batch) < self.current_batch_size:
                    batch.append(group.pop(0))
                if not group:
                    group_lists.remove(group)
            
            if batch:
                batches.append(batch)
        
        return batches


class MemoryOptimizer:
    """
    Memory optimization utilities for training.
    
    Handles:
    - Memory monitoring
    - Garbage collection optimization
    - Memory-efficient data structures
    - Memory leak detection
    """
    
    def __init__(self, memory_threshold: float = 0.85):
        """
        Initialize memory optimizer.
        
        Args:
            memory_threshold: Memory usage threshold for optimization
        """
        self.memory_threshold = memory_threshold
        self.memory_history = []
        
    def get_memory_usage(self) -> float:
        """Get current memory usage as fraction of available memory."""
        try:
            import psutil
            memory = psutil.virtual_memory()
            return memory.percent / 100.0
        except ImportError:
            logger.warning("psutil not available for memory monitoring")
            return 0.0
    
    def optimize_memory(self) -> Dict[str, Any]:
        """
        Perform memory optimization.
        
        Returns:
            Dictionary with optimization results
        """
        import gc
        
        initial_memory = self.get_memory_usage()
        
        # Force garbage collection
        collected = gc.collect()
        
        # Clear unnecessary caches
        self._clear_function_caches()
        
        final_memory = self.get_memory_usage()
        memory_freed = initial_memory - final_memory
        
        self.memory_history.append(final_memory)
        
        result = {
            "initial_memory": initial_memory,
            "final_memory": final_memory,
            "memory_freed": memory_freed,
            "objects_collected": collected,
            "optimization_performed": memory_freed > 0.01,  # 1% improvement
        }
        
        if result["optimization_performed"]:
            logger.info(f"Memory optimized: {memory_freed:.2%} freed, {collected} objects collected")
        
        return result
    
    def _clear_function_caches(self):
        """Clear LRU caches and other function caches."""
        # This would clear specific caches in the AZR system
        # For now, just demonstrate the concept
        if hasattr(self, '_cached_functions'):
            for func in self._cached_functions:
                if hasattr(func, 'cache_clear'):
                    func.cache_clear()
    
    def should_optimize(self) -> bool:
        """Check if memory optimization should be performed."""
        current_usage = self.get_memory_usage()
        return current_usage > self.memory_threshold
    
    def get_memory_stats(self) -> Dict[str, Any]:
        """Get memory usage statistics."""
        current = self.get_memory_usage()
        
        if self.memory_history:
            avg_usage = sum(self.memory_history) / len(self.memory_history)
            max_usage = max(self.memory_history)
            min_usage = min(self.memory_history)
        else:
            avg_usage = max_usage = min_usage = current
        
        return {
            "current_usage": current,
            "average_usage": avg_usage,
            "max_usage": max_usage,
            "min_usage": min_usage,
            "threshold": self.memory_threshold,
            "should_optimize": self.should_optimize(),
        }


class PerformanceProfiler:
    """
    Performance profiling and monitoring for AZR training.
    
    Tracks:
    - Function execution times
    - Memory usage patterns
    - I/O bottlenecks
    - Cache performance
    """
    
    def __init__(self):
        """Initialize performance profiler."""
        self.profiles = {}
        self.active_profiles = {}
        
    def profile_function(self, func_name: str = None):
        """Decorator for profiling function performance."""
        def decorator(func):
            name = func_name or func.__name__
            
            @wraps(func)
            def wrapper(*args, **kwargs):
                return self._profile_execution(name, func, *args, **kwargs)
            
            return wrapper
        return decorator
    
    def _profile_execution(self, name: str, func: Callable, *args, **kwargs):
        """Profile function execution."""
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
            raise
        finally:
            end_time = time.time()
            end_memory = self._get_memory_usage()
            
            profile_data = {
                "duration": end_time - start_time,
                "memory_delta": end_memory - start_memory,
                "success": success,
                "error": error,
                "timestamp": start_time,
            }
            
            self._record_profile(name, profile_data)
        
        return result
    
    def _record_profile(self, name: str, profile_data: Dict[str, Any]):
        """Record profile data for a function."""
        if name not in self.profiles:
            self.profiles[name] = []
        
        self.profiles[name].append(profile_data)
        
        # Keep only recent profiles (last 100 calls)
        if len(self.profiles[name]) > 100:
            self.profiles[name] = self.profiles[name][-100:]
    
    def _get_memory_usage(self) -> float:
        """Get current memory usage in MB."""
        try:
            import psutil
            process = psutil.Process()
            return process.memory_info().rss / 1024 / 1024
        except ImportError:
            return 0.0
    
    def get_profile_summary(self, name: str) -> Dict[str, Any]:
        """Get performance summary for a function."""
        if name not in self.profiles or not self.profiles[name]:
            return {"error": f"No profile data for {name}"}
        
        profiles = self.profiles[name]
        durations = [p["duration"] for p in profiles if p["success"]]
        memory_deltas = [p["memory_delta"] for p in profiles if p["success"]]
        
        if not durations:
            return {"error": f"No successful executions for {name}"}
        
        return {
            "function": name,
            "total_calls": len(profiles),
            "successful_calls": len(durations),
            "avg_duration": sum(durations) / len(durations),
            "min_duration": min(durations),
            "max_duration": max(durations),
            "avg_memory_delta": sum(memory_deltas) / len(memory_deltas) if memory_deltas else 0,
            "total_time": sum(durations),
            "success_rate": len(durations) / len(profiles),
        }
    
    def get_overall_stats(self) -> Dict[str, Any]:
        """Get overall performance statistics."""
        total_calls = sum(len(profiles) for profiles in self.profiles.values())
        
        if total_calls == 0:
            return {"message": "No profile data available"}
        
        function_stats = {}
        for name in self.profiles:
            summary = self.get_profile_summary(name)
            if "error" not in summary:
                function_stats[name] = summary
        
        # Find slowest functions
        slowest_functions = sorted(
            function_stats.items(),
            key=lambda x: x[1]["avg_duration"],
            reverse=True
        )[:5]
        
        # Find memory-intensive functions
        memory_intensive = sorted(
            function_stats.items(),
            key=lambda x: abs(x[1]["avg_memory_delta"]),
            reverse=True
        )[:5]
        
        return {
            "total_functions_profiled": len(self.profiles),
            "total_function_calls": total_calls,
            "slowest_functions": [(name, stats["avg_duration"]) for name, stats in slowest_functions],
            "memory_intensive_functions": [(name, stats["avg_memory_delta"]) for name, stats in memory_intensive],
            "function_details": function_stats,
        }


# Global instances for easy access
_task_cache = TaskCache()
_parallel_processor = ParallelTaskProcessor()
_batch_processor = BatchProcessor()
_memory_optimizer = MemoryOptimizer()
_profiler = PerformanceProfiler()


def cached_operation(cache_key_func: Callable = None, ttl: float = 3600.0):
    """
    Decorator for caching expensive operations.
    
    Args:
        cache_key_func: Function to generate cache key from arguments
        ttl: Time-to-live for cached results
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            # Generate cache key
            if cache_key_func:
                cache_key = cache_key_func(*args, **kwargs)
            else:
                # Default: hash function name and arguments
                key_data = (func.__name__, str(args), str(sorted(kwargs.items())))
                cache_key = hashlib.md5(str(key_data).encode()).hexdigest()
            
            # Try to get from cache
            cached_result = _task_cache.get(cache_key)
            if cached_result is not None:
                return cached_result
            
            # Compute and cache result
            result = func(*args, **kwargs)
            _task_cache.put(cache_key, result)
            
            return result
        
        return wrapper
    return decorator


def get_performance_stats() -> Dict[str, Any]:
    """Get comprehensive performance statistics."""
    return {
        "cache_stats": _task_cache.get_stats(),
        "memory_stats": _memory_optimizer.get_memory_stats(),
        "profiler_stats": _profiler.get_overall_stats(),
        "batch_processor": {
            "current_batch_size": _batch_processor.current_batch_size,
            "max_batch_size": _batch_processor.max_batch_size,
        },
        "parallel_processor": {
            "max_workers": _parallel_processor.max_workers,
            "use_processes": _parallel_processor.use_processes,
        },
    }


def optimize_performance() -> Dict[str, Any]:
    """Run comprehensive performance optimization."""
    results = {}
    
    # Memory optimization
    if _memory_optimizer.should_optimize():
        results["memory_optimization"] = _memory_optimizer.optimize_memory()
    
    # Cache cleanup
    cache_stats_before = _task_cache.get_stats()
    if cache_stats_before["size"] > cache_stats_before["max_size"] * 0.8:
        # Clear old cache entries
        _task_cache.clear()
        results["cache_cleared"] = True
    
    results["performance_stats"] = get_performance_stats()
    
    return results


if __name__ == "__main__":
    # Demo performance optimization
    print("🚀 AZR Performance Optimization Demo")
    print("=" * 40)
    
    # Test caching
    @cached_operation()
    def expensive_computation(x):
        time.sleep(0.1)  # Simulate expensive operation
        return x * x
    
    start_time = time.time()
    result1 = expensive_computation(5)  # Cache miss
    first_call_time = time.time() - start_time
    
    start_time = time.time()
    result2 = expensive_computation(5)  # Cache hit
    second_call_time = time.time() - start_time
    
    print(f"First call (cache miss): {first_call_time:.3f}s")
    print(f"Second call (cache hit): {second_call_time:.3f}s")
    print(f"Speedup: {first_call_time / max(second_call_time, 0.001):.1f}x")
    
    # Show performance stats
    stats = get_performance_stats()
    print(f"\nCache hit rate: {stats['cache_stats']['hit_rate']:.2%}")
    print(f"Memory usage: {stats['memory_stats']['current_usage']:.2%}")