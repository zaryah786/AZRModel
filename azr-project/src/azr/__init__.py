"""
Absolute Zero Reasoner (AZR) - Self-play reinforcement learning for reasoning models.

This package implements the AZR system described in "Absolute Zero: Reinforced Self-play 
Reasoning with Zero Data", where a single language model plays dual roles as proposer 
and solver to improve reasoning capabilities through self-play.
"""

__version__ = "0.1.0"
__author__ = "AZR Team"
__email__ = "azr@example.com"

from .config import AZRConfig
from .models import BaseModel
from .training import AZRTrainer

__all__ = [
    "AZRConfig",
    "BaseModel", 
    "AZRTrainer",
]