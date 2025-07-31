"""Task quality analyzer for AZR system."""

import ast
import re
import math
import statistics
from typing import Dict, Any, List, Optional, Set, Tuple
from collections import Counter, defaultdict
from dataclasses import dataclass

from ..tasks import BaseTask, TaskType
from ..utils import get_logger

logger = get_logger(__name__)


@dataclass
class ComplexityMetrics:
    """Container for code complexity metrics."""
    cyclomatic_complexity: int
    halstead_difficulty: float
    halstead_volume: float
    lines_of_code: int
    ast_nodes: int
    nesting_depth: int


@dataclass
class TaskQualityReport:
    """Container for task quality analysis results."""
    task_id: str
    task_type: str
    complexity_metrics: ComplexityMetrics
    diversity_score: float
    quality_score: float
    issues: List[str]
    recommendations: List[str]


class TaskQualityAnalyzer:
    """
    Analyzes the quality of proposed tasks in the AZR system.
    
    Provides comprehensive analysis including:
    - Code complexity metrics (cyclomatic, Halstead)
    - Task diversity measurements
    - Quality scoring and recommendations
    - Pattern analysis and issue detection
    """
    
    def __init__(self):
        """Initialize the task quality analyzer."""
        self.analyzed_tasks = []
        self.pattern_cache = defaultdict(set)
        self.complexity_history = []
        
    def analyze_proposed_tasks(self, tasks: List[BaseTask]) -> Dict[str, Any]:
        """
        Analyze a batch of proposed tasks for quality and diversity.
        
        Args:
            tasks: List of tasks to analyze
            
        Returns:
            Dictionary with comprehensive analysis results
        """
        logger.info(f"Analyzing {len(tasks)} proposed tasks...")
        
        if not tasks:
            return self._empty_analysis_result()
        
        # Analyze individual tasks
        task_reports = []
        for task in tasks:
            try:
                report = self.analyze_single_task(task)
                task_reports.append(report)
                self.analyzed_tasks.append(task)
            except Exception as e:
                logger.warning(f"Failed to analyze task {task.task_id}: {str(e)}")
        
        if not task_reports:
            return self._empty_analysis_result()
        
        # Compute batch-level metrics
        batch_analysis = self._analyze_task_batch(task_reports, tasks)
        
        # Update pattern cache
        self._update_pattern_cache(tasks)
        
        logger.info(f"Task analysis completed. Average quality: {batch_analysis['average_quality']:.3f}")
        
        return batch_analysis
    
    def analyze_single_task(self, task: BaseTask) -> TaskQualityReport:
        """
        Analyze a single task for quality metrics.
        
        Args:
            task: Task to analyze
            
        Returns:
            TaskQualityReport with detailed analysis
        """
        issues = []
        recommendations = []
        
        # Extract program code
        program_code = getattr(task, 'program', '')
        if not program_code:
            issues.append("Task has no program code")
            return TaskQualityReport(
                task_id=task.task_id,
                task_type=task.task_type.value,
                complexity_metrics=ComplexityMetrics(0, 0, 0, 0, 0, 0),
                diversity_score=0.0,
                quality_score=0.0,
                issues=issues,
                recommendations=["Add valid program code"]
            )
        
        # Compute complexity metrics
        complexity_metrics = self._compute_complexity_metrics(program_code)
        self.complexity_history.append(complexity_metrics)
        
        # Compute diversity score
        diversity_score = self._compute_diversity_score(task, program_code)
        
        # Identify issues and generate recommendations
        issues.extend(self._identify_code_issues(program_code, complexity_metrics))
        recommendations.extend(self._generate_recommendations(complexity_metrics, diversity_score, task))
        
        # Compute overall quality score
        quality_score = self._compute_quality_score(complexity_metrics, diversity_score, len(issues))
        
        return TaskQualityReport(
            task_id=task.task_id,
            task_type=task.task_type.value,
            complexity_metrics=complexity_metrics,
            diversity_score=diversity_score,
            quality_score=quality_score,
            issues=issues,
            recommendations=recommendations
        )
    
    def _compute_complexity_metrics(self, code: str) -> ComplexityMetrics:
        """Compute various code complexity metrics."""
        try:
            tree = ast.parse(code)
        except SyntaxError:
            logger.warning("Cannot parse code for complexity analysis")
            return ComplexityMetrics(0, 0, 0, 0, 0, 0)
        
        # Basic metrics
        lines_of_code = len([line for line in code.split('\n') if line.strip()])
        ast_nodes = sum(1 for _ in ast.walk(tree))
        
        # Cyclomatic complexity
        cyclomatic_complexity = self._compute_cyclomatic_complexity(tree)
        
        # Halstead metrics
        halstead_difficulty, halstead_volume = self._compute_halstead_metrics(tree)
        
        # Nesting depth
        nesting_depth = self._compute_nesting_depth(tree)
        
        return ComplexityMetrics(
            cyclomatic_complexity=cyclomatic_complexity,
            halstead_difficulty=halstead_difficulty,
            halstead_volume=halstead_volume,
            lines_of_code=lines_of_code,
            ast_nodes=ast_nodes,
            nesting_depth=nesting_depth
        )
    
    def _compute_cyclomatic_complexity(self, tree: ast.AST) -> int:
        """Compute cyclomatic complexity of AST."""
        complexity = 1  # Base complexity
        
        for node in ast.walk(tree):
            # Decision points that increase complexity
            if isinstance(node, (ast.If, ast.While, ast.For, ast.AsyncFor)):
                complexity += 1
            elif isinstance(node, ast.ExceptHandler):
                complexity += 1
            elif isinstance(node, (ast.And, ast.Or)):
                complexity += 1
            elif isinstance(node, ast.comprehension):
                complexity += 1
        
        return complexity
    
    def _compute_halstead_metrics(self, tree: ast.AST) -> Tuple[float, float]:
        """Compute Halstead difficulty and volume metrics."""
        operators = Counter()
        operands = Counter()
        
        for node in ast.walk(tree):
            # Count operators
            if isinstance(node, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Mod, ast.Pow)):
                operators[type(node).__name__] += 1
            elif isinstance(node, (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE)):
                operators[type(node).__name__] += 1
            elif isinstance(node, (ast.And, ast.Or, ast.Not)):
                operators[type(node).__name__] += 1
            elif isinstance(node, (ast.If, ast.While, ast.For, ast.Return)):
                operators[type(node).__name__] += 1
            
            # Count operands
            elif isinstance(node, ast.Name):
                operands[node.id] += 1
            elif isinstance(node, (ast.Constant, ast.Num, ast.Str)):
                operands[str(node)] += 1
        
        # Halstead metrics
        n1 = len(operators)  # Number of distinct operators
        n2 = len(operands)   # Number of distinct operands
        N1 = sum(operators.values())  # Total operators
        N2 = sum(operands.values())   # Total operands
        
        if n1 == 0 or n2 == 0:
            return 0.0, 0.0
        
        vocabulary = n1 + n2
        length = N1 + N2
        
        if length == 0:
            return 0.0, 0.0
        
        volume = length * math.log2(vocabulary) if vocabulary > 0 else 0.0
        difficulty = (n1 / 2) * (N2 / n2) if n2 > 0 else 0.0
        
        return difficulty, volume
    
    def _compute_nesting_depth(self, tree: ast.AST) -> int:
        """Compute maximum nesting depth."""
        def get_depth(node, current_depth=0):
            max_depth = current_depth
            
            # Nodes that increase nesting
            if isinstance(node, (ast.If, ast.While, ast.For, ast.AsyncFor, ast.With, ast.AsyncWith)):
                current_depth += 1
                max_depth = max(max_depth, current_depth)
            elif isinstance(node, ast.FunctionDef):
                current_depth += 1
                max_depth = max(max_depth, current_depth)
            
            # Recursively check children
            for child in ast.iter_child_nodes(node):
                child_depth = get_depth(child, current_depth)
                max_depth = max(max_depth, child_depth)
            
            return max_depth
        
        return get_depth(tree)
    
    def _compute_diversity_score(self, task: BaseTask, code: str) -> float:
        """Compute how diverse this task is compared to existing tasks."""
        if not self.analyzed_tasks:
            return 1.0  # First task is perfectly diverse
        
        # Extract code patterns
        current_patterns = self._extract_code_patterns(code)
        
        # Compare with existing tasks
        similarity_scores = []
        
        for existing_task in self.analyzed_tasks[-20:]:  # Compare with recent tasks
            existing_code = getattr(existing_task, 'program', '')
            if not existing_code:
                continue
            
            existing_patterns = self._extract_code_patterns(existing_code)
            similarity = self._compute_pattern_similarity(current_patterns, existing_patterns)
            similarity_scores.append(similarity)
        
        if not similarity_scores:
            return 1.0
        
        # Diversity is inverse of maximum similarity
        max_similarity = max(similarity_scores)
        diversity_score = 1.0 - max_similarity
        
        return max(0.0, min(1.0, diversity_score))
    
    def _extract_code_patterns(self, code: str) -> Set[str]:
        """Extract patterns from code for diversity analysis."""
        patterns = set()
        
        try:
            tree = ast.parse(code)
            
            # AST node patterns
            for node in ast.walk(tree):
                patterns.add(type(node).__name__)
            
            # Control flow patterns
            control_flow = []
            for node in ast.walk(tree):
                if isinstance(node, (ast.If, ast.While, ast.For)):
                    control_flow.append(type(node).__name__)
            patterns.add("_".join(control_flow) if control_flow else "linear")
            
            # Operation patterns
            operations = []
            for node in ast.walk(tree):
                if isinstance(node, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Mod, ast.Pow)):
                    operations.append(type(node).__name__)
            if operations:
                patterns.add("ops_" + "_".join(sorted(set(operations))))
            
            # Variable usage patterns
            variables = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Name):
                    variables.add(node.id)
            patterns.add(f"vars_{len(variables)}")
            
        except SyntaxError:
            # Fallback to text-based patterns
            patterns.add("syntax_error")
        
        return patterns
    
    def _compute_pattern_similarity(self, patterns1: Set[str], patterns2: Set[str]) -> float:
        """Compute similarity between two pattern sets."""
        if not patterns1 or not patterns2:
            return 0.0
        
        intersection = patterns1.intersection(patterns2)
        union = patterns1.union(patterns2)
        
        return len(intersection) / len(union) if union else 0.0
    
    def _identify_code_issues(self, code: str, complexity: ComplexityMetrics) -> List[str]:
        """Identify potential issues with the code."""
        issues = []
        
        # Complexity issues
        if complexity.cyclomatic_complexity > 10:
            issues.append("High cyclomatic complexity")
        
        if complexity.nesting_depth > 4:
            issues.append("Excessive nesting depth")
        
        if complexity.lines_of_code > 50:
            issues.append("Code too long")
        elif complexity.lines_of_code < 3:
            issues.append("Code too short")
        
        # Code quality issues
        if "pass" in code and code.count("pass") > 1:
            issues.append("Multiple pass statements")
        
        if re.search(r'import\s+os|import\s+sys|import\s+subprocess', code):
            issues.append("Potentially unsafe imports")
        
        if "while True" in code and "break" not in code:
            issues.append("Potential infinite loop")
        
        # Function structure issues
        if "def main" not in code:
            issues.append("Missing main function")
        
        if "return" not in code:
            issues.append("Function may not return value")
        
        return issues
    
    def _generate_recommendations(self, complexity: ComplexityMetrics, diversity: float, task: BaseTask) -> List[str]:
        """Generate recommendations for improving task quality."""
        recommendations = []
        
        # Complexity recommendations
        if complexity.cyclomatic_complexity < 2:
            recommendations.append("Consider adding conditional logic")
        elif complexity.cyclomatic_complexity > 8:
            recommendations.append("Consider simplifying the logic")
        
        if complexity.nesting_depth == 0:
            recommendations.append("Consider adding nested structures")
        elif complexity.nesting_depth > 3:
            recommendations.append("Consider reducing nesting depth")
        
        # Diversity recommendations  
        if diversity < 0.3:
            recommendations.append("Task is very similar to existing tasks")
        
        # Task-specific recommendations
        if task.task_type == TaskType.DEDUCTION:
            if complexity.lines_of_code < 5:
                recommendations.append("Deduction tasks benefit from more complex logic")
        
        elif task.task_type == TaskType.ABDUCTION:
            recommendations.append("Ensure multiple inputs produce the same output")
        
        elif task.task_type == TaskType.INDUCTION:
            recommendations.append("Provide clear input-output pattern examples")
        
        return recommendations
    
    def _compute_quality_score(self, complexity: ComplexityMetrics, diversity: float, num_issues: int) -> float:
        """Compute overall quality score for the task."""
        # Base score from complexity (normalized)
        complexity_score = min(1.0, complexity.cyclomatic_complexity / 6.0)  # Target 3-6 complexity
        if complexity.cyclomatic_complexity > 6:
            complexity_score = max(0.3, 1.0 - (complexity.cyclomatic_complexity - 6) * 0.1)
        
        # Diversity contribution
        diversity_score = diversity
        
        # Issue penalty
        issue_penalty = min(0.5, num_issues * 0.1)
        
        # Combined score
        quality_score = (0.4 * complexity_score + 0.4 * diversity_score + 0.2) - issue_penalty
        
        return max(0.0, min(1.0, quality_score))
    
    def _analyze_task_batch(self, task_reports: List[TaskQualityReport], tasks: List[BaseTask]) -> Dict[str, Any]:
        """Analyze a batch of tasks for overall metrics."""
        if not task_reports:
            return self._empty_analysis_result()
        
        # Quality statistics
        quality_scores = [report.quality_score for report in task_reports]
        diversity_scores = [report.diversity_score for report in task_reports]
        
        # Complexity statistics
        complexities = [report.complexity_metrics.cyclomatic_complexity for report in task_reports]
        
        # Task type distribution
        type_distribution = Counter(report.task_type for report in task_reports)
        
        # Success rate analysis
        high_quality_tasks = sum(1 for score in quality_scores if score > 0.7)
        success_rate = high_quality_tasks / len(quality_scores)
        
        # Issue analysis
        all_issues = []
        for report in task_reports:
            all_issues.extend(report.issues)
        issue_distribution = Counter(all_issues)
        
        return {
            # Quality metrics
            "average_quality": statistics.mean(quality_scores),
            "quality_std": statistics.stdev(quality_scores) if len(quality_scores) > 1 else 0.0,
            "high_quality_rate": success_rate,
            
            # Diversity metrics
            "average_diversity": statistics.mean(diversity_scores),
            "diversity_std": statistics.stdev(diversity_scores) if len(diversity_scores) > 1 else 0.0,
            
            # Complexity metrics
            "average_complexity": statistics.mean(complexities),
            "complexity_range": (min(complexities), max(complexities)),
            
            # Distribution analysis
            "task_type_distribution": dict(type_distribution),
            "total_tasks_analyzed": len(task_reports),
            
            # Issue analysis
            "total_issues": len(all_issues),
            "common_issues": dict(issue_distribution.most_common(5)),
            
            # Detailed reports
            "task_reports": task_reports,
            
            # Recommendations
            "batch_recommendations": self._generate_batch_recommendations(task_reports),
        }
    
    def _generate_batch_recommendations(self, task_reports: List[TaskQualityReport]) -> List[str]:
        """Generate recommendations for the entire batch."""
        recommendations = []
        
        quality_scores = [report.quality_score for report in task_reports]
        diversity_scores = [report.diversity_score for report in task_reports]
        
        avg_quality = statistics.mean(quality_scores)
        avg_diversity = statistics.mean(diversity_scores)
        
        if avg_quality < 0.5:
            recommendations.append("Overall task quality is low - consider revising generation prompts")
        
        if avg_diversity < 0.4:
            recommendations.append("Tasks lack diversity - increase temperature or modify reference sampling")
        
        # Check for common issues
        all_issues = []
        for report in task_reports:
            all_issues.extend(report.issues)
        
        issue_counts = Counter(all_issues)
        for issue, count in issue_counts.most_common(3):
            if count > len(task_reports) * 0.3:  # If >30% of tasks have this issue
                recommendations.append(f"Common issue detected: {issue}")
        
        return recommendations
    
    def _update_pattern_cache(self, tasks: List[BaseTask]):
        """Update the pattern cache with new tasks."""
        for task in tasks:
            code = getattr(task, 'program', '')
            if code:
                patterns = self._extract_code_patterns(code)
                self.pattern_cache[task.task_type].update(patterns)
    
    def _empty_analysis_result(self) -> Dict[str, Any]:
        """Return empty analysis result structure."""
        return {
            "average_quality": 0.0,
            "quality_std": 0.0,
            "high_quality_rate": 0.0,
            "average_diversity": 0.0,
            "diversity_std": 0.0,
            "average_complexity": 0.0,
            "complexity_range": (0, 0),
            "task_type_distribution": {},
            "total_tasks_analyzed": 0,
            "total_issues": 0,
            "common_issues": {},
            "task_reports": [],
            "batch_recommendations": ["No tasks to analyze"],
        }
    
    def get_analysis_summary(self) -> Dict[str, Any]:
        """Get summary of all analysis performed."""
        if not self.complexity_history:
            return {"message": "No tasks analyzed yet"}
        
        complexities = [c.cyclomatic_complexity for c in self.complexity_history]
        
        return {
            "total_tasks_analyzed": len(self.analyzed_tasks),
            "complexity_trend": {
                "mean": statistics.mean(complexities),
                "std": statistics.stdev(complexities) if len(complexities) > 1 else 0.0,
                "min": min(complexities),
                "max": max(complexities),
            },
            "pattern_diversity": {
                task_type.value: len(patterns) 
                for task_type, patterns in self.pattern_cache.items()
            },
            "recent_analysis": len([t for t in self.analyzed_tasks[-10:]]),
        }
    
    def reset_analysis_history(self):
        """Reset the analysis history and caches."""
        self.analyzed_tasks.clear()
        self.pattern_cache.clear()
        self.complexity_history.clear()
        logger.info("Task analysis history reset")


if __name__ == "__main__":
    # Demo the analyzer
    from ..tasks import DeductionTask, TaskMetadata, TaskDifficulty
    
    # Create sample tasks
    sample_tasks = [
        DeductionTask(
            task_id="demo_1",
            program="def main(x):\n    return x * 2",
            input_data=5,
            expected_output=10,
            metadata=TaskMetadata(difficulty=TaskDifficulty.EASY)
        ),
        DeductionTask(
            task_id="demo_2", 
            program="def main(x):\n    if x > 0:\n        return x * x\n    else:\n        return -x",
            input_data=3,
            expected_output=9,
            metadata=TaskMetadata(difficulty=TaskDifficulty.MEDIUM)
        ),
    ]
    
    # Analyze tasks
    analyzer = TaskQualityAnalyzer()
    analysis = analyzer.analyze_proposed_tasks(sample_tasks)
    
    print("Task Quality Analysis Demo:")
    print(f"Average Quality: {analysis['average_quality']:.3f}")
    print(f"Average Diversity: {analysis['average_diversity']:.3f}")
    print(f"Total Issues: {analysis['total_issues']}")
    print("Recommendations:", analysis['batch_recommendations'])