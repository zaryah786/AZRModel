"""Reinforcement Learning trainer for AZR."""

from typing import Dict, Any, Optional, List
import torch
import torch.nn.functional as F
from torch.optim import Adam
from accelerate import Accelerator

from ..models import BaseModel
from ..utils import get_logger

logger = get_logger(__name__)


class RLTrainer:
    """Reinforcement learning trainer for the AZR system."""

    def __init__(
        self,
        model: BaseModel,
        config: Dict[str, Any],
        accelerator: Optional[Accelerator] = None,
    ):
        self.model = model
        self.config = config
        self.accelerator = accelerator
        
        # Setup optimizer
        self.optimizer = Adam(
            model.model.parameters(),
            lr=config.get("learning_rate", 1e-5),
            weight_decay=config.get("weight_decay", 0.01),
        )
        
        if accelerator:
            self.model.model, self.optimizer = accelerator.prepare(
                self.model.model, self.optimizer
            )

    def update(self, training_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Perform RL update using training data.

        Args:
            training_data: Dict containing proposer_data and solver_data

        Returns:
            Dictionary with training metrics
        """
        metrics = {}
        
        # Update proposer (learnability-based rewards)
        if training_data.get("proposer_data"):
            proposer_metrics = self._update_proposer(training_data["proposer_data"])
            metrics.update({f"proposer_{k}": v for k, v in proposer_metrics.items()})
        
        # Update solver (accuracy-based rewards)  
        if training_data.get("solver_data"):
            solver_metrics = self._update_solver(training_data["solver_data"])
            metrics.update({f"solver_{k}": v for k, v in solver_metrics.items()})
        
        return metrics

    def _update_proposer(self, proposer_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Update model for proposer role using learnability rewards."""
        if not proposer_data:
            return {"loss": 0.0, "samples": 0}
        
        total_loss = 0.0
        num_samples = 0
        
        self.model.model.train()
        
        for batch_data in self._create_batches(proposer_data):
            batch_loss = self._compute_proposer_loss(batch_data)
            
            if self.accelerator:
                self.accelerator.backward(batch_loss)
            else:
                batch_loss.backward()
            
            # Gradient clipping
            if self.accelerator:
                self.accelerator.clip_grad_norm_(
                    self.model.model.parameters(),
                    self.config.get("max_grad_norm", 1.0)
                )
            else:
                torch.nn.utils.clip_grad_norm_(
                    self.model.model.parameters(),
                    self.config.get("max_grad_norm", 1.0)
                )
            
            self.optimizer.step()
            self.optimizer.zero_grad()
            
            total_loss += batch_loss.item()
            num_samples += len(batch_data)
        
        return {
            "loss": total_loss / max(len(proposer_data), 1),
            "samples": num_samples,
        }

    def _update_solver(self, solver_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Update model for solver role using accuracy rewards."""
        if not solver_data:
            return {"loss": 0.0, "samples": 0}
        
        total_loss = 0.0
        num_samples = 0
        
        self.model.model.train()
        
        for batch_data in self._create_batches(solver_data):
            batch_loss = self._compute_solver_loss(batch_data)
            
            if self.accelerator:
                self.accelerator.backward(batch_loss)
            else:
                batch_loss.backward()
            
            # Gradient clipping
            if self.accelerator:
                self.accelerator.clip_grad_norm_(
                    self.model.model.parameters(),
                    self.config.get("max_grad_norm", 1.0)
                )
            else:
                torch.nn.utils.clip_grad_norm_(
                    self.model.model.parameters(),
                    self.config.get("max_grad_norm", 1.0)
                )
            
            self.optimizer.step()
            self.optimizer.zero_grad()
            
            total_loss += batch_loss.item()
            num_samples += len(batch_data)
        
        return {
            "loss": total_loss / max(len(solver_data), 1),
            "samples": num_samples,
        }

    def _compute_proposer_loss(self, batch_data: List[Dict[str, Any]]) -> torch.Tensor:
        """Compute loss for proposer training using REINFORCE."""
        total_loss = 0.0
        
        for item in batch_data:
            prompt = item["prompt"]
            reward = item["reward"]
            
            # Get model probability for the generated task
            inputs = self.model.tokenizer(prompt, return_tensors="pt", padding=True)
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.model.model(**inputs)
                log_probs = F.log_softmax(outputs.logits, dim=-1)
            
            # Simplified REINFORCE loss: -log_prob * reward
            # In practice, you'd need more sophisticated policy gradient implementation
            loss = -log_probs.mean() * reward
            total_loss += loss
        
        return total_loss / len(batch_data)

    def _compute_solver_loss(self, batch_data: List[Dict[str, Any]]) -> torch.Tensor:
        """Compute loss for solver training using REINFORCE."""
        total_loss = 0.0
        
        for item in batch_data:
            prompt = item["prompt"]
            solution = item["solution"]
            reward = item["reward"]
            
            # Combine prompt and solution for training
            full_text = prompt + solution
            inputs = self.model.tokenizer(full_text, return_tensors="pt", padding=True, truncation=True)
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
            
            outputs = self.model.model(**inputs, labels=inputs["input_ids"])
            
            # Weight the loss by the reward
            loss = outputs.loss * reward
            total_loss += loss
        
        return total_loss / len(batch_data)

    def _create_batches(self, data: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
        """Create batches from training data."""
        batch_size = self.config.get("batch_size", 4)
        batches = []
        
        for i in range(0, len(data), batch_size):
            batch = data[i:i + batch_size]
            batches.append(batch)
        
        return batches