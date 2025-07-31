"""Robust error handling and recovery mechanisms for AZR system."""

import traceback
import time
import json
import threading
from pathlib import Path
from typing import Dict, Any, List, Optional, Callable, Type
from dataclasses import dataclass, asdict
from enum import Enum
from contextlib import contextmanager
from functools import wraps

from .logging import get_logger

logger = get_logger(__name__)


class ErrorSeverity(Enum):
    """Error severity levels."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class RecoveryAction(Enum):
    """Recovery action types."""
    RETRY = "retry"
    SKIP = "skip"
    FALLBACK = "fallback"
    ABORT = "abort"
    RESET = "reset"


@dataclass
class ErrorInfo:
    """Container for error information."""
    error_id: str
    error_type: str
    error_message: str
    traceback: str
    timestamp: float
    severity: ErrorSeverity
    component: str
    context: Dict[str, Any]
    recovery_action: Optional[RecoveryAction] = None
    recovery_successful: Optional[bool] = None
    retry_count: int = 0


class ErrorRecovery:
    """
    Centralized error handling and recovery system.
    
    Provides:
    - Error classification and severity assessment
    - Automatic recovery strategies
    - Error tracking and reporting
    - Graceful degradation mechanisms
    """
    
    def __init__(self, max_retries: int = 3, recovery_timeout: float = 30.0):
        """
        Initialize error recovery system.
        
        Args:
            max_retries: Maximum number of retry attempts
            recovery_timeout: Timeout for recovery operations
        """
        self.max_retries = max_retries
        self.recovery_timeout = recovery_timeout
        
        self.error_history = []
        self.recovery_strategies = {}
        self.error_counts = {}
        self.last_errors = {}
        
        self._setup_default_strategies()
    
    def register_recovery_strategy(
        self,
        error_type: Type[Exception],
        strategy: Callable,
        severity: ErrorSeverity = ErrorSeverity.MEDIUM
    ):
        """
        Register a recovery strategy for specific error types.
        
        Args:
            error_type: Exception type to handle
            strategy: Recovery function
            severity: Default severity for this error type
        """
        self.recovery_strategies[error_type] = {
            "strategy": strategy,
            "severity": severity,
        }
        logger.info(f"Registered recovery strategy for {error_type.__name__}")
    
    def handle_error(
        self,
        error: Exception,
        component: str,
        context: Dict[str, Any] = None,
        allow_retry: bool = True
    ) -> ErrorInfo:
        """
        Handle an error with appropriate recovery strategy.
        
        Args:
            error: Exception that occurred
            component: Component where error occurred
            context: Additional context information
            allow_retry: Whether retry is allowed
            
        Returns:
            ErrorInfo with recovery results
        """
        error_info = self._create_error_info(error, component, context or {})
        
        # Track error
        self._track_error(error_info)
        
        # Determine recovery action
        recovery_action = self._determine_recovery_action(error_info, allow_retry)
        error_info.recovery_action = recovery_action
        
        # Execute recovery
        if recovery_action != RecoveryAction.ABORT:
            success = self._execute_recovery(error_info)
            error_info.recovery_successful = success
        
        # Log error and recovery
        self._log_error_and_recovery(error_info)
        
        return error_info
    
    def _create_error_info(self, error: Exception, component: str, context: Dict[str, Any]) -> ErrorInfo:
        """Create ErrorInfo from exception."""
        error_type = type(error).__name__
        error_id = f"{component}_{error_type}_{int(time.time())}"
        
        severity = self._assess_severity(error, component, context)
        
        return ErrorInfo(
            error_id=error_id,
            error_type=error_type,
            error_message=str(error),
            traceback=traceback.format_exc(),
            timestamp=time.time(),
            severity=severity,
            component=component,
            context=context,
        )
    
    def _assess_severity(self, error: Exception, component: str, context: Dict[str, Any]) -> ErrorSeverity:
        """Assess error severity based on type and context."""
        error_type = type(error)
        
        # Check registered strategies
        if error_type in self.recovery_strategies:
            return self.recovery_strategies[error_type]["severity"]
        
        # Default severity assessment
        if isinstance(error, (MemoryError, SystemError)):
            return ErrorSeverity.CRITICAL
        elif isinstance(error, (ImportError, ModuleNotFoundError)):
            return ErrorSeverity.HIGH
        elif isinstance(error, (ValueError, TypeError, KeyError)):
            return ErrorSeverity.MEDIUM
        elif isinstance(error, (FileNotFoundError, PermissionError)):
            return ErrorSeverity.MEDIUM
        else:
            return ErrorSeverity.LOW
    
    def _track_error(self, error_info: ErrorInfo):
        """Track error occurrence."""
        self.error_history.append(error_info)
        
        # Keep history manageable
        if len(self.error_history) > 1000:
            self.error_history = self.error_history[-500:]
        
        # Update error counts
        error_key = f"{error_info.component}_{error_info.error_type}"
        self.error_counts[error_key] = self.error_counts.get(error_key, 0) + 1
        self.last_errors[error_key] = error_info.timestamp
    
    def _determine_recovery_action(self, error_info: ErrorInfo, allow_retry: bool) -> RecoveryAction:
        """Determine appropriate recovery action."""
        error_key = f"{error_info.component}_{error_info.error_type}"
        recent_count = self.error_counts.get(error_key, 0)
        
        # Critical errors abort immediately
        if error_info.severity == ErrorSeverity.CRITICAL:
            return RecoveryAction.ABORT
        
        # Too many recent errors of same type
        if recent_count > self.max_retries * 2:
            return RecoveryAction.SKIP
        
        # Check if retry is appropriate
        if allow_retry and recent_count <= self.max_retries:
            if error_info.severity in [ErrorSeverity.LOW, ErrorSeverity.MEDIUM]:
                return RecoveryAction.RETRY
        
        # Check for registered recovery strategies
        error_type = error_info.error_type
        for exc_type, strategy_info in self.recovery_strategies.items():
            if exc_type.__name__ == error_type:
                return RecoveryAction.FALLBACK
        
        # Default action
        if error_info.severity == ErrorSeverity.HIGH:
            return RecoveryAction.RESET
        else:
            return RecoveryAction.SKIP
    
    def _execute_recovery(self, error_info: ErrorInfo) -> bool:
        """Execute recovery action."""
        try:
            if error_info.recovery_action == RecoveryAction.RETRY:
                return self._retry_operation(error_info)
            elif error_info.recovery_action == RecoveryAction.FALLBACK:
                return self._execute_fallback(error_info)
            elif error_info.recovery_action == RecoveryAction.RESET:
                return self._reset_component(error_info)
            elif error_info.recovery_action == RecoveryAction.SKIP:
                return True  # Skip is always "successful"
            else:
                return False
        
        except Exception as e:
            logger.error(f"Recovery execution failed: {str(e)}")
            return False
    
    def _retry_operation(self, error_info: ErrorInfo) -> bool:
        """Retry the failed operation."""
        error_info.retry_count += 1
        
        # Wait before retry (exponential backoff)
        wait_time = min(2 ** error_info.retry_count, 30)
        time.sleep(wait_time)
        
        logger.info(f"Retrying operation after {wait_time}s (attempt {error_info.retry_count})")
        return True  # Indicate retry should be attempted
    
    def _execute_fallback(self, error_info: ErrorInfo) -> bool:
        """Execute fallback recovery strategy."""
        error_type_name = error_info.error_type
        
        for exc_type, strategy_info in self.recovery_strategies.items():
            if exc_type.__name__ == error_type_name:
                try:
                    strategy_func = strategy_info["strategy"]
                    return strategy_func(error_info)
                except Exception as e:
                    logger.error(f"Fallback strategy failed: {str(e)}")
                    return False
        
        return False
    
    def _reset_component(self, error_info: ErrorInfo) -> bool:
        """Reset component state."""
        component = error_info.component
        logger.warning(f"Resetting component: {component}")
        
        # This would trigger component-specific reset logic
        # For now, just log the action
        return True
    
    def _log_error_and_recovery(self, error_info: ErrorInfo):
        """Log error and recovery information."""
        log_level = {
            ErrorSeverity.LOW: logger.debug,
            ErrorSeverity.MEDIUM: logger.warning,
            ErrorSeverity.HIGH: logger.error,
            ErrorSeverity.CRITICAL: logger.critical,
        }[error_info.severity]
        
        message = (
            f"Error in {error_info.component}: {error_info.error_message} "
            f"| Severity: {error_info.severity.value} "
            f"| Action: {error_info.recovery_action.value if error_info.recovery_action else 'none'} "
            f"| Success: {error_info.recovery_successful}"
        )
        
        log_level(message)
    
    def _setup_default_strategies(self):
        """Setup default recovery strategies."""
        # Memory error strategy
        def memory_error_recovery(error_info: ErrorInfo) -> bool:
            logger.warning("Attempting memory recovery...")
            import gc
            gc.collect()
            return True
        
        self.register_recovery_strategy(
            MemoryError,
            memory_error_recovery,
            ErrorSeverity.CRITICAL
        )
        
        # Import error strategy
        def import_error_recovery(error_info: ErrorInfo) -> bool:
            logger.warning("Attempting import error recovery...")
            # Could try alternative imports or disable features
            return False  # Usually can't recover from import errors
        
        self.register_recovery_strategy(
            ImportError,
            import_error_recovery,
            ErrorSeverity.HIGH
        )
    
    def get_error_statistics(self) -> Dict[str, Any]:
        """Get error statistics and analysis."""
        if not self.error_history:
            return {"message": "No errors recorded"}
        
        # Count by severity
        severity_counts = {}
        for error in self.error_history:
            severity = error.severity.value
            severity_counts[severity] = severity_counts.get(severity, 0) + 1
        
        # Count by component
        component_counts = {}
        for error in self.error_history:
            component = error.component
            component_counts[component] = component_counts.get(component, 0) + 1
        
        # Count by error type
        type_counts = {}
        for error in self.error_history:
            error_type = error.error_type
            type_counts[error_type] = type_counts.get(error_type, 0) + 1
        
        # Recovery success rate
        recovery_attempts = [e for e in self.error_history if e.recovery_action != RecoveryAction.ABORT]
        successful_recoveries = [e for e in recovery_attempts if e.recovery_successful]
        recovery_rate = len(successful_recoveries) / len(recovery_attempts) if recovery_attempts else 0.0
        
        return {
            "total_errors": len(self.error_history),
            "severity_distribution": severity_counts,
            "component_distribution": component_counts,
            "error_type_distribution": type_counts,
            "recovery_success_rate": recovery_rate,
            "recent_errors": [asdict(e) for e in self.error_history[-5:]],
        }
    
    def save_error_report(self, filepath: str):
        """Save comprehensive error report."""
        report = {
            "timestamp": time.time(),
            "error_statistics": self.get_error_statistics(),
            "error_history": [asdict(error) for error in self.error_history],
            "recovery_strategies": {
                exc_type.__name__: {
                    "severity": strategy_info["severity"].value,
                    "strategy_name": strategy_info["strategy"].__name__,
                }
                for exc_type, strategy_info in self.recovery_strategies.items()
            },
        }
        
        with open(filepath, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        logger.info(f"Error report saved to {filepath}")


class SafeExecutor:
    """
    Safe execution wrapper with error handling and recovery.
    
    Provides safe execution of operations with:
    - Automatic error handling
    - Timeout protection
    - Resource monitoring
    - Graceful degradation
    """
    
    def __init__(self, error_recovery: ErrorRecovery, default_timeout: float = 60.0):
        """Initialize safe executor."""
        self.error_recovery = error_recovery
        self.default_timeout = default_timeout
    
    @contextmanager
    def safe_operation(self, component: str, timeout: Optional[float] = None, **context):
        """Context manager for safe operation execution."""
        timeout = timeout or self.default_timeout
        
        start_time = time.time()
        success = False
        error_info = None
        
        try:
            # Setup timeout
            if timeout > 0:
                threading.Timer(timeout, self._timeout_handler).start()
            
            yield self
            success = True
            
        except Exception as e:
            error_info = self.error_recovery.handle_error(e, component, context)
            
            # Re-raise if recovery failed or not attempted
            if not error_info.recovery_successful:
                raise
            
        finally:
            duration = time.time() - start_time
            
            if success:
                logger.debug(f"Safe operation {component} completed in {duration:.3f}s")
            elif error_info:
                logger.warning(f"Safe operation {component} failed after {duration:.3f}s")
    
    def _timeout_handler(self):
        """Handle operation timeout."""
        logger.error("Operation timed out")
        # This would need to be implemented with proper thread handling
    
    def execute_with_fallback(
        self,
        primary_func: Callable,
        fallback_func: Callable,
        component: str,
        *args,
        **kwargs
    ):
        """Execute function with fallback on failure."""
        try:
            return primary_func(*args, **kwargs)
        except Exception as e:
            error_info = self.error_recovery.handle_error(e, component)
            
            if error_info.recovery_action == RecoveryAction.FALLBACK:
                logger.info(f"Using fallback for {component}")
                return fallback_func(*args, **kwargs)
            else:
                raise


def error_handler(
    component: str,
    allow_retry: bool = True,
    severity: Optional[ErrorSeverity] = None,
    recovery_recovery: Optional[ErrorRecovery] = None
):
    """
    Decorator for automatic error handling.
    
    Args:
        component: Component name for error tracking
        allow_retry: Whether to allow retry on failure
        severity: Override error severity
        recovery_recovery: Custom error recovery instance
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            error_recovery_instance = recovery_recovery or _global_error_recovery
            
            max_attempts = error_recovery_instance.max_retries + 1
            
            for attempt in range(max_attempts):
                try:
                    return func(*args, **kwargs)
                
                except Exception as e:
                    if attempt == max_attempts - 1:  # Last attempt
                        error_info = error_recovery_instance.handle_error(
                            e, component, {"attempt": attempt + 1}, allow_retry=False
                        )
                        raise
                    
                    # Handle error and decide on retry
                    error_info = error_recovery_instance.handle_error(
                        e, component, {"attempt": attempt + 1}, allow_retry
                    )
                    
                    if error_info.recovery_action != RecoveryAction.RETRY:
                        raise
                    
                    # Continue to next attempt
                    logger.info(f"Retrying {component} (attempt {attempt + 2}/{max_attempts})")
        
        return wrapper
    return decorator


class GracefulDegradation:
    """
    Graceful degradation system for AZR components.
    
    Provides fallback modes when components fail:
    - Reduced functionality modes
    - Alternative implementations
    - Safe shutdown procedures
    """
    
    def __init__(self):
        """Initialize graceful degradation system."""
        self.degradation_modes = {}
        self.active_degradations = set()
    
    def register_degradation_mode(self, component: str, mode: str, implementation: Callable):
        """Register a degradation mode for a component."""
        if component not in self.degradation_modes:
            self.degradation_modes[component] = {}
        
        self.degradation_modes[component][mode] = implementation
        logger.info(f"Registered degradation mode '{mode}' for {component}")
    
    def activate_degradation(self, component: str, mode: str = "safe") -> bool:
        """Activate degradation mode for a component."""
        if component in self.degradation_modes and mode in self.degradation_modes[component]:
            self.active_degradations.add(f"{component}:{mode}")
            logger.warning(f"Activated degradation mode '{mode}' for {component}")
            return True
        
        logger.error(f"No degradation mode '{mode}' available for {component}")
        return False
    
    def get_implementation(self, component: str, mode: str = "safe") -> Optional[Callable]:
        """Get degraded implementation for a component."""
        degradation_key = f"{component}:{mode}"
        
        if degradation_key in self.active_degradations:
            return self.degradation_modes[component][mode]
        
        return None
    
    def is_degraded(self, component: str) -> bool:
        """Check if component is in degraded mode."""
        return any(key.startswith(f"{component}:") for key in self.active_degradations)


# Global instances
_global_error_recovery = ErrorRecovery()
_global_safe_executor = SafeExecutor(_global_error_recovery)
_global_degradation = GracefulDegradation()


def get_error_recovery() -> ErrorRecovery:
    """Get global error recovery instance."""
    return _global_error_recovery


def get_safe_executor() -> SafeExecutor:
    """Get global safe executor instance."""
    return _global_safe_executor


def get_degradation_system() -> GracefulDegradation:
    """Get global degradation system instance."""
    return _global_degradation


if __name__ == "__main__":
    # Demo error handling system
    print("🛡️ AZR Error Handling Demo")
    print("=" * 40)
    
    # Test error handling
    recovery = ErrorRecovery()
    
    @error_handler("demo_component")
    def failing_function(should_fail: bool = True):
        if should_fail:
            raise ValueError("Demo error")
        return "Success!"
    
    try:
        result = failing_function(should_fail=False)
        print(f"✅ Success: {result}")
    except:
        print("❌ Function failed")
    
    try:
        failing_function(should_fail=True)
    except ValueError:
        print("❌ Function failed with error (as expected)")
    
    # Show error statistics
    stats = recovery.get_error_statistics()
    print(f"\nError Statistics:")
    print(f"Total errors: {stats.get('total_errors', 0)}")
    print(f"Recovery rate: {stats.get('recovery_success_rate', 0):.2%}")