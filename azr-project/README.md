# Absolute Zero Reasoner (AZR)

A self-play reinforcement learning system that trains reasoning models without any human-curated data, based on the research paper "Absolute Zero: Reinforced Self-play Reasoning with Zero Data".

## Overview

AZR is a system where a single language model plays two roles:

1. **Proposer**: Generates coding tasks to maximize learning progress
2. **Solver**: Attempts to solve the proposed tasks to improve reasoning

The system uses three types of reasoning tasks:
- **Deduction**: Given program + input → predict output
- **Abduction**: Given program + output → infer input  
- **Induction**: Given input/output pairs + description → synthesize program

## Installation

### Prerequisites

- Python 3.8+
- CUDA-compatible GPU (recommended)
- 16GB+ RAM (32GB+ recommended for larger models)

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd azr-project
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install the package:
```bash
pip install -e .
```

Or install with development dependencies:
```bash
pip install -e ".[dev]"
```

4. Set up environment variables:
```bash
cp .env.example .env
# Edit .env with your configuration
```

## Quick Start

### Basic Training

1. Start training with default configuration:
```bash
python scripts/train.py
```

2. Start training with custom config:
```bash
python scripts/train.py --config configs/custom_config.yaml
```

3. Resume from checkpoint:
```bash
python scripts/train.py --resume checkpoints/checkpoint-500
```

### Using Different Models

Edit `configs/config.yaml` to use different base models:

```yaml
model:
  name: "meta-llama/Llama-2-7b-hf"  # or any HuggingFace model
  load_in_4bit: true  # For memory efficiency
```

### Monitoring Training

The system supports Weights & Biases for experiment tracking:

1. Install wandb: `pip install wandb`
2. Login: `wandb login`
3. Set your entity in the config:
```yaml
use_wandb: true
wandb_project: "azr-training"
wandb_entity: "your-username"
```

## Project Structure

```
azr-project/
├── src/azr/                     # Main source code
│   ├── models/                  # Model handling
│   ├── tasks/                   # Task generation (deduction, abduction, induction)
│   ├── training/                # Training pipeline and RL components
│   ├── rewards/                 # Reward system implementations
│   ├── environment/             # Code execution sandbox
│   ├── evaluation/              # Benchmarking and metrics
│   ├── utils/                   # Utility functions
│   └── config/                  # Configuration management
├── configs/                     # YAML configuration files
├── scripts/                     # Training and evaluation scripts
├── tests/                       # Unit tests
├── notebooks/                   # Jupyter notebooks for analysis
├── data/                        # Training buffers and datasets
└── logs/                        # Training logs and checkpoints
```

## Configuration

The system uses a hierarchical YAML configuration system. Key sections:

### Model Configuration
```yaml
model:
  name: "Qwen/Qwen2.5-7B-Instruct"
  device: null  # Auto-detect
  load_in_4bit: true  # For memory efficiency
```

### Training Configuration
```yaml
training:
  max_steps: 1000
  buffer_size: 10000
  tasks_per_proposal: 10
  log_interval: 10
```

### Reward System
```yaml
rewards:
  learnability_weight: 1.0  # Proposer reward weight
  accuracy_weight: 1.0      # Solver reward weight
```

## Key Features

### Safety and Sandboxing
- Safe code execution with restricted imports
- Timeout mechanisms for code execution
- Memory usage monitoring
- Determinism validation

### Adaptive Difficulty
- Curriculum learning based on solver performance
- Dynamic task difficulty adjustment
- Balanced task type distribution

### Comprehensive Logging
- Detailed metrics tracking
- Weights & Biases integration
- Rich console output with progress bars
- Checkpoint management

### Educational Integration
- APIs designed for educational applications
- Difficulty adaptation for students
- Progress tracking interfaces

## Development

### Running Tests
```bash
pytest tests/
```

### Code Formatting
```bash
black src/ tests/
isort src/ tests/
flake8 src/ tests/
```

### Adding New Task Types

1. Create a new task class inheriting from `BaseTask`
2. Implement required methods: `generate_prompt()`, `validate_solution()`, etc.
3. Add the task type to the proposer's generation logic
4. Update configuration as needed

Example:
```python
from azr.tasks import BaseTask, TaskType, TaskResult

class MyCustomTask(BaseTask):
    def __init__(self, task_id: str, ...):
        super().__init__(task_id, TaskType.CUSTOM, ...)
    
    def generate_prompt(self) -> str:
        return "Your custom prompt here"
    
    def validate_solution(self, solution: str) -> TaskResult:
        # Your validation logic
        pass
```

## Troubleshooting

### Common Issues

1. **Out of Memory**: 
   - Enable 4-bit quantization: `load_in_4bit: true`
   - Reduce batch size: `batch_size: 2`
   - Use a smaller model

2. **Slow Training**:
   - Increase batch size if memory allows
   - Reduce logging frequency
   - Use GPU acceleration

3. **Model Loading Issues**:
   - Check HuggingFace model name
   - Verify authentication token if using gated models
   - Ensure sufficient disk space for model cache

### Debug Mode

Enable detailed logging:
```bash
python scripts/train.py --debug
```

## Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature-name`
3. Make your changes and add tests
4. Run the test suite: `pytest`
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Citation

If you use this implementation in your research, please cite:

```bibtex
@article{azr2024,
  title={Absolute Zero Reasoner: Self-play Reinforcement Learning for Reasoning},
  author={Your Name},
  journal={arXiv preprint},
  year={2024}
}
```

## Acknowledgments

- Based on the "Absolute Zero: Reinforced Self-play Reasoning with Zero Data" research
- Built using HuggingFace Transformers, PyTorch, and Accelerate
- Inspired by educational applications and curriculum learning research