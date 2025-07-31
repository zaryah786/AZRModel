"""Training monitor dashboard for AZR system."""

import time
import threading
from typing import Dict, Any, List, Optional
from collections import deque
from datetime import datetime, timedelta
import json

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.layout import Layout
from rich.live import Live
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn
from rich.text import Text
from rich import box

from .logging import get_logger

logger = get_logger(__name__)


class TrainingMonitor:
    """
    Real-time training monitor dashboard for AZR system.
    
    Provides live metrics display with:
    - Training progress and speed
    - Buffer sizes and growth
    - Reward distributions
    - Task generation statistics
    - Resource usage monitoring
    """

    def __init__(self, update_interval: float = 2.0):
        """
        Initialize the training monitor.

        Args:
            update_interval: Update frequency in seconds
        """
        self.console = Console()
        self.update_interval = update_interval
        
        # Metrics storage
        self.metrics_history = deque(maxlen=100)
        self.start_time = time.time()
        self.last_update = time.time()
        
        # Current metrics
        self.current_metrics = {
            "step": 0,
            "total_steps": 1000,
            "buffer_size": 0,
            "propose_reward": 0.0,
            "solve_reward": 0.0,
            "acceptance_rate": 0.0,
            "solve_success_rate": 0.0,
            "buffer_sizes": {"deduction": 0, "abduction": 0, "induction": 0},
            "generation_stats": {},
            "eval_metrics": {},
            "memory_usage": 0.0,
            "training_speed": 0.0,
        }
        
        # Display state
        self.is_running = False
        self.live_display = None
        self._lock = threading.Lock()

    def start_monitoring(self):
        """Start the live monitoring dashboard."""
        self.is_running = True
        self.start_time = time.time()
        
        layout = self._create_layout()
        
        with Live(layout, console=self.console, refresh_per_second=0.5) as live:
            self.live_display = live
            while self.is_running:
                try:
                    layout = self._create_layout()
                    live.update(layout)
                    time.sleep(self.update_interval)
                except KeyboardInterrupt:
                    break
                except Exception as e:
                    logger.error(f"Monitor error: {str(e)}")
                    time.sleep(self.update_interval)

    def stop_monitoring(self):
        """Stop the monitoring dashboard."""
        self.is_running = False

    def update_metrics(self, metrics: Dict[str, Any]):
        """
        Update the current metrics.

        Args:
            metrics: Dictionary with updated metrics
        """
        with self._lock:
            # Update current metrics
            self.current_metrics.update(metrics)
            
            # Add to history with timestamp
            timestamped_metrics = {
                "timestamp": time.time(),
                **metrics
            }
            self.metrics_history.append(timestamped_metrics)
            
            # Update training speed
            self._update_training_speed()

    def _update_training_speed(self):
        """Update training speed calculation."""
        current_time = time.time()
        if len(self.metrics_history) >= 2:
            recent_metrics = list(self.metrics_history)[-10:]  # Last 10 updates
            if len(recent_metrics) >= 2:
                time_diff = recent_metrics[-1]["timestamp"] - recent_metrics[0]["timestamp"]
                step_diff = recent_metrics[-1].get("step", 0) - recent_metrics[0].get("step", 0)
                
                if time_diff > 0:
                    steps_per_second = step_diff / time_diff
                    self.current_metrics["training_speed"] = steps_per_second * 3600  # Steps per hour

    def _create_layout(self) -> Layout:
        """Create the dashboard layout."""
        layout = Layout()
        
        # Split into header and body
        layout.split(
            Layout(name="header", size=3),
            Layout(name="body"),
        )
        
        # Split body into left and right panels
        layout["body"].split_row(
            Layout(name="left"),
            Layout(name="right"),
        )
        
        # Split left into training and buffer panels
        layout["left"].split(
            Layout(name="training", ratio=2),
            Layout(name="buffer", ratio=1),
        )
        
        # Split right into rewards and stats panels
        layout["right"].split(
            Layout(name="rewards", ratio=1),
            Layout(name="stats", ratio=1),
        )
        
        # Fill each panel
        layout["header"].update(self._create_header_panel())
        layout["training"].update(self._create_training_panel())
        layout["buffer"].update(self._create_buffer_panel())
        layout["rewards"].update(self._create_rewards_panel())
        layout["stats"].update(self._create_stats_panel())
        
        return layout

    def _create_header_panel(self) -> Panel:
        """Create the header panel with overall status."""
        current_step = self.current_metrics["step"]
        total_steps = self.current_metrics["total_steps"]
        progress_pct = (current_step / max(total_steps, 1)) * 100
        
        elapsed_time = time.time() - self.start_time
        elapsed_str = str(timedelta(seconds=int(elapsed_time)))
        
        if current_step > 0:
            estimated_total = (elapsed_time / current_step) * total_steps
            remaining_time = max(0, estimated_total - elapsed_time)
            remaining_str = str(timedelta(seconds=int(remaining_time)))
        else:
            remaining_str = "Unknown"
        
        header_text = (
            f"🤖 AZR Training Monitor | "
            f"Step {current_step}/{total_steps} ({progress_pct:.1f}%) | "
            f"Elapsed: {elapsed_str} | "
            f"Remaining: {remaining_str}"
        )
        
        return Panel(
            Text(header_text, style="bold blue"),
            title="Absolute Zero Reasoner",
            box=box.ROUNDED
        )

    def _create_training_panel(self) -> Panel:
        """Create the training progress panel."""
        table = Table(title="Training Progress", show_header=True, header_style="bold magenta")
        table.add_column("Metric", style="cyan", no_wrap=True)
        table.add_column("Current", style="green")
        table.add_column("Average", style="yellow")
        table.add_column("Trend", style="blue")
        
        # Calculate averages and trends
        recent_metrics = list(self.metrics_history)[-10:]
        
        def get_avg_and_trend(key: str) -> tuple:
            values = [m.get(key, 0) for m in recent_metrics if key in m]
            if not values:
                return 0.0, "→"
            
            avg = sum(values) / len(values)
            if len(values) >= 2:
                trend = "↗" if values[-1] > values[0] else "↘" if values[-1] < values[0] else "→"
            else:
                trend = "→"
            return avg, trend
        
        # Training metrics
        metrics_to_show = [
            ("Training Speed", "training_speed", "steps/hour"),
            ("Solve Success Rate", "solve_success_rate", "%"),
            ("Task Acceptance Rate", "acceptance_rate", "%"),
            ("Buffer Size", "buffer_size", "tasks"),
        ]
        
        for label, key, unit in metrics_to_show:
            current = self.current_metrics.get(key, 0)
            avg, trend = get_avg_and_trend(key)
            
            if unit == "%":
                current_str = f"{current * 100:.1f}%"
                avg_str = f"{avg * 100:.1f}%"
            elif unit == "steps/hour":
                current_str = f"{current:.0f}"
                avg_str = f"{avg:.0f}"
            else:
                current_str = f"{current:.0f}"
                avg_str = f"{avg:.0f}"
            
            table.add_row(label, current_str, avg_str, trend)
        
        return Panel(table, title="📊 Training Metrics", box=box.ROUNDED)

    def _create_buffer_panel(self) -> Panel:
        """Create the buffer status panel."""
        table = Table(title="Task Buffer Status", show_header=True, header_style="bold magenta")
        table.add_column("Task Type", style="cyan")
        table.add_column("Count", style="green")
        table.add_column("Percentage", style="yellow")
        
        buffer_sizes = self.current_metrics.get("buffer_sizes", {})
        total_tasks = sum(buffer_sizes.values())
        
        for task_type, count in buffer_sizes.items():
            percentage = (count / max(total_tasks, 1)) * 100
            table.add_row(
                task_type.title(),
                str(count),
                f"{percentage:.1f}%"
            )
        
        table.add_row("", "", "", style="dim")
        table.add_row("Total", str(total_tasks), "100.0%", style="bold")
        
        return Panel(table, title="📦 Buffer Status", box=box.ROUNDED)

    def _create_rewards_panel(self) -> Panel:
        """Create the rewards tracking panel."""
        table = Table(title="Reward Tracking", show_header=True, header_style="bold magenta")
        table.add_column("Reward Type", style="cyan")
        table.add_column("Current", style="green")
        table.add_column("Moving Avg", style="yellow")
        table.add_column("Best", style="blue")
        
        # Calculate moving averages
        recent_metrics = list(self.metrics_history)[-20:]
        
        def get_reward_stats(key: str) -> tuple:
            values = [m.get(key, 0) for m in recent_metrics if key in m]
            if not values:
                return 0.0, 0.0, 0.0
            
            current = values[-1] if values else 0.0
            avg = sum(values) / len(values)
            best = max(values)
            return current, avg, best
        
        # Reward metrics
        reward_types = [
            ("Propose Reward", "propose_reward"),
            ("Solve Reward", "solve_reward"),
            ("Eval Success Rate", "eval_success_rate"),
        ]
        
        for label, key in reward_types:
            current, avg, best = get_reward_stats(key)
            table.add_row(
                label,
                f"{current:.3f}",
                f"{avg:.3f}",
                f"{best:.3f}"
            )
        
        return Panel(table, title="🏆 Rewards", box=box.ROUNDED)

    def _create_stats_panel(self) -> Panel:
        """Create the statistics panel."""
        generation_stats = self.current_metrics.get("generation_stats", {})
        eval_metrics = self.current_metrics.get("eval_metrics", {})
        
        stats_text = []
        
        # Generation statistics
        if generation_stats:
            success_rate = generation_stats.get("success_rate", 0) * 100
            total_attempts = generation_stats.get("total_attempts", 0)
            stats_text.append(f"📝 Task Generation:")
            stats_text.append(f"   Success Rate: {success_rate:.1f}%")
            stats_text.append(f"   Total Attempts: {total_attempts}")
            stats_text.append("")
        
        # Evaluation metrics
        if eval_metrics:
            eval_success = eval_metrics.get("eval_success_rate", 0) * 100
            eval_tasks = eval_metrics.get("eval_total_tasks", 0)
            stats_text.append(f"🎯 Evaluation:")
            stats_text.append(f"   Success Rate: {eval_success:.1f}%")
            stats_text.append(f"   Tasks Evaluated: {eval_tasks}")
            stats_text.append("")
        
        # System information
        memory_usage = self.current_metrics.get("memory_usage", 0)
        stats_text.append(f"💻 System:")
        stats_text.append(f"   Memory Usage: {memory_usage:.1f} MB")
        stats_text.append(f"   Uptime: {str(timedelta(seconds=int(time.time() - self.start_time)))}")
        
        if not stats_text:
            stats_text = ["No statistics available yet..."]
        
        return Panel(
            "\n".join(stats_text),
            title="📈 Statistics",
            box=box.ROUNDED
        )

    def get_metrics_summary(self) -> Dict[str, Any]:
        """Get a summary of current metrics."""
        with self._lock:
            return {
                "current_step": self.current_metrics.get("step", 0),
                "total_steps": self.current_metrics.get("total_steps", 0),
                "buffer_size": self.current_metrics.get("buffer_size", 0),
                "training_speed": self.current_metrics.get("training_speed", 0),
                "uptime": time.time() - self.start_time,
                "metrics_collected": len(self.metrics_history),
            }

    def save_metrics(self, filepath: str):
        """Save metrics history to file."""
        with self._lock:
            data = {
                "start_time": self.start_time,
                "current_metrics": self.current_metrics,
                "metrics_history": list(self.metrics_history),
            }
            
            with open(filepath, "w") as f:
                json.dump(data, f, indent=2, default=str)
            
            logger.info(f"Metrics saved to {filepath}")

    def load_metrics(self, filepath: str):
        """Load metrics history from file."""
        try:
            with open(filepath, "r") as f:
                data = json.load(f)
            
            with self._lock:
                self.start_time = data.get("start_time", time.time())
                self.current_metrics.update(data.get("current_metrics", {}))
                
                # Restore metrics history
                history = data.get("metrics_history", [])
                self.metrics_history.clear()
                self.metrics_history.extend(history)
            
            logger.info(f"Metrics loaded from {filepath}")
            
        except Exception as e:
            logger.error(f"Error loading metrics: {str(e)}")


class SimpleProgressTracker:
    """Simple progress tracker for non-interactive environments."""

    def __init__(self):
        self.console = Console()
        self.start_time = time.time()
        self.last_log_time = time.time()

    def update(self, metrics: Dict[str, Any]):
        """Update and optionally log progress."""
        current_time = time.time()
        
        # Log every 30 seconds or on significant progress
        if (current_time - self.last_log_time > 30 or 
            metrics.get("step", 0) % 50 == 0):
            
            self._log_progress(metrics)
            self.last_log_time = current_time

    def _log_progress(self, metrics: Dict[str, Any]):
        """Log current progress."""
        step = metrics.get("step", 0)
        total_steps = metrics.get("total_steps", 1000)
        buffer_size = metrics.get("buffer_size", 0)
        propose_reward = metrics.get("propose_reward", 0)
        solve_reward = metrics.get("solve_reward", 0)
        
        elapsed = time.time() - self.start_time
        steps_per_second = step / max(elapsed, 1)
        
        progress_text = (
            f"Step {step}/{total_steps} | "
            f"Buffer: {buffer_size} | "
            f"ProposeR: {propose_reward:.3f} | "
            f"SolveR: {solve_reward:.3f} | "
            f"Speed: {steps_per_second * 3600:.0f} steps/hour"
        )
        
        self.console.print(f"🚀 {progress_text}")


if __name__ == "__main__":
    # Demo the monitor
    import random
    
    monitor = TrainingMonitor()
    
    def simulate_training():
        """Simulate training updates."""
        for step in range(100):
            metrics = {
                "step": step,
                "total_steps": 100,
                "buffer_size": 50 + step,
                "propose_reward": random.uniform(0.2, 0.8),
                "solve_reward": random.uniform(0.3, 0.9),
                "acceptance_rate": random.uniform(0.6, 0.95),
                "solve_success_rate": random.uniform(0.4, 0.8),
                "buffer_sizes": {
                    "deduction": 20 + step // 3,
                    "abduction": 15 + step // 4,
                    "induction": 15 + step // 5,
                },
                "generation_stats": {
                    "success_rate": random.uniform(0.7, 0.95),
                    "total_attempts": step * 10,
                },
                "memory_usage": random.uniform(1000, 2000),
            }
            
            monitor.update_metrics(metrics)
            time.sleep(0.1)
        
        monitor.stop_monitoring()
    
    # Start monitoring in background
    monitor_thread = threading.Thread(target=monitor.start_monitoring)
    monitor_thread.daemon = True
    monitor_thread.start()
    
    # Simulate training
    simulate_training()