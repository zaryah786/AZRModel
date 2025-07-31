"""Configuration management for AZR."""

from dataclasses import dataclass, field
from typing import Dict, Any, Optional
import yaml
from pathlib import Path


@dataclass
class ModelConfig:
    """Model configuration."""
    name: str = "Qwen/Qwen2.5-7B-Instruct"
    device: Optional[str] = None
    load_in_8bit: bool = False
    load_in_4bit: bool = False
    trust_remote_code: bool = True
    cache_dir: Optional[str] = None


@dataclass
class TrainingConfig:
    """Training configuration."""
    max_steps: int = 1000
    buffer_size: int = 10000
    tasks_per_proposal: int = 10
    tasks_per_solve_batch: int = 20
    min_tasks_for_update: int = 50
    
    # Intervals
    log_interval: int = 10
    eval_interval: int = 100
    propose_interval: int = 5
    buffer_save_interval: int = 100
    
    # Sampling and management
    sampling_strategy: str = "diverse"
    max_task_age: float = 3600.0
    min_task_quality: float = 0.1
    
    # Paths
    checkpoint_dir: str = "./checkpoints"
    buffer_save_path: str = "./data/task_buffer.json"
    
    # Early stopping
    early_stopping: bool = True
    early_stopping_patience: int = 5
    early_stopping_threshold: float = 0.01


@dataclass
class RLTrainingConfig:
    """RL training configuration."""
    learning_rate: float = 1e-5
    weight_decay: float = 0.01
    batch_size: int = 4
    max_grad_norm: float = 1.0


@dataclass
class ProposerConfig:
    """Proposer configuration."""
    temperature: float = 0.8
    top_p: float = 0.9
    max_tokens: int = 512


@dataclass
class SolverConfig:
    """Solver configuration."""
    temperature: float = 0.7
    top_p: float = 0.9
    max_tokens: int = 512


@dataclass
class RewardConfig:
    """Reward system configuration."""
    learnability_weight: float = 1.0
    accuracy_weight: float = 1.0
    
    learnability: Dict[str, Any] = field(default_factory=lambda: {
        "learning_window": 10,
        "difficulty_weight": 0.3,
        "novelty_weight": 0.2,
        "progress_weight": 0.5,
    })
    
    accuracy: Dict[str, Any] = field(default_factory=lambda: {
        "correctness_weight": 0.7,
        "reasoning_weight": 0.2,
        "efficiency_weight": 0.1,
    })


@dataclass
class EvaluationConfig:
    """Evaluation configuration."""
    num_eval_tasks: int = 100
    eval_task_types: list = field(default_factory=lambda: ["deduction", "abduction", "induction"])


@dataclass
class AZRConfig:
    """Main AZR configuration."""
    # Model and training
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    rl_training: RLTrainingConfig = field(default_factory=RLTrainingConfig)
    
    # Components
    proposer: ProposerConfig = field(default_factory=ProposerConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)
    rewards: RewardConfig = field(default_factory=RewardConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    
    # Logging and tracking
    use_wandb: bool = True
    wandb_project: str = "azr-training"
    wandb_entity: Optional[str] = None
    log_level: str = "INFO"
    
    @classmethod
    def from_yaml(cls, path: str) -> "AZRConfig":
        """Load configuration from YAML file."""
        with open(path, 'r') as f:
            data = yaml.safe_load(f)
        
        # Convert nested dicts to dataclass instances
        config = cls()
        for key, value in data.items():
            if hasattr(config, key):
                if isinstance(getattr(config, key), type(config.model)):
                    # Handle nested dataclass
                    nested_config = getattr(config, key)
                    for nested_key, nested_value in value.items():
                        if hasattr(nested_config, nested_key):
                            setattr(nested_config, nested_key, nested_value)
                else:
                    setattr(config, key, value)
        
        return config
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        def _to_dict(obj):
            if hasattr(obj, '__dict__'):
                return {k: _to_dict(v) for k, v in obj.__dict__.items()}
            elif isinstance(obj, (list, tuple)):
                return [_to_dict(item) for item in obj]
            elif isinstance(obj, dict):
                return {k: _to_dict(v) for k, v in obj.items()}
            else:
                return obj
        
        return _to_dict(self)
    
    def save_yaml(self, path: str):
        """Save configuration to YAML file."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, indent=2)