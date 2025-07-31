#!/usr/bin/env python3
"""Quick test of the AZR training system."""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from azr.config import AZRConfig
from azr.models import BaseModel
from azr.training import AZRTrainer
from azr.utils import setup_logging

def test_azr_system():
    """Test the complete AZR system with a minimal configuration."""
    print("🚀 Testing AZR System...")
    
    # Create minimal config for testing
    config = AZRConfig()
    
    # Override settings for quick test
    config.model.name = "gpt2"  # Smaller model for testing
    config.training.max_steps = 5
    config.training.tasks_per_proposal = 3
    config.training.tasks_per_solve_batch = 5
    config.training.min_tasks_for_update = 2
    config.training.log_interval = 1
    config.training.eval_interval = 3
    config.use_wandb = False
    config.training.checkpoint_dir = "./test_checkpoints"
    
    print(f"📋 Config: {config.training.max_steps} steps, {config.model.name} model")
    
    # Setup logging
    setup_logging("INFO")
    
    try:
        # Initialize model (using a small model for testing)
        print("🤖 Loading model...")
        model = BaseModel(
            model_name=config.model.name,
            device="cpu",  # Use CPU for testing
            torch_dtype=None,
        )
        print(f"✅ Model loaded: {model.count_parameters():,} parameters")
        
        # Initialize trainer
        print("🎯 Initializing AZR trainer...")
        trainer = AZRTrainer(config, model)
        print(f"✅ Trainer initialized with {len(trainer.task_buffer)} seed tasks")
        
        # Run a few training steps
        print("🏃 Running training steps...")
        final_metrics = trainer.train()
        
        # Print results
        print("\n📊 Training Results:")
        print(f"   Final performance: {final_metrics.get('eval_success_rate', 0.0):.3f}")
        print(f"   Buffer size: {final_metrics.get('buffer_final_size', 0)}")
        print(f"   Training time: {final_metrics.get('total_time', 0.0):.2f}s")
        
        # Show buffer stats
        buffer_stats = trainer.task_buffer.get_buffer_stats()
        print(f"   Task acceptance rate: {buffer_stats.get('acceptance_rate', 0.0):.3f}")
        print(f"   Buffer composition: {buffer_stats['buffer_sizes']}")
        
        print("\n✅ AZR system test completed successfully!")
        return True
        
    except Exception as e:
        print(f"\n❌ Test failed with error: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_azr_system()
    sys.exit(0 if success else 1)