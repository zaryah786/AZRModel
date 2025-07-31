#!/usr/bin/env python3
"""Main training script for AZR."""

import argparse
import os
from pathlib import Path

from accelerate import Accelerator
import torch

from azr.config import AZRConfig
from azr.models import BaseModel
from azr.training import AZRTrainer
from azr.utils import setup_logging, get_logger


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description="Train AZR model")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Config file path")
    parser.add_argument("--resume", type=str, help="Resume from checkpoint")
    parser.add_argument("--device", type=str, help="Device to use")
    parser.add_argument("--debug", action="store_true", help="Enable debug mode")
    
    args = parser.parse_args()
    
    # Load configuration
    if os.path.exists(args.config):
        config = AZRConfig.from_yaml(args.config)
    else:
        print(f"Config file {args.config} not found, using defaults")
        config = AZRConfig()
    
    # Override device if specified
    if args.device:
        config.model.device = args.device
    
    # Set debug mode
    if args.debug:
        config.log_level = "DEBUG"
        config.training.log_interval = 1
    
    # Setup logging
    log_file = Path(config.training.checkpoint_dir) / "training.log"
    setup_logging(config.log_level, str(log_file))
    logger = get_logger(__name__)
    
    logger.info("Starting AZR training")
    logger.info(f"Configuration: {config}")
    
    # Setup accelerator for distributed training
    accelerator = Accelerator(
        gradient_accumulation_steps=1,
        mixed_precision="fp16" if torch.cuda.is_available() else "no",
        log_with="wandb" if config.use_wandb else None,
        project_dir=config.training.checkpoint_dir,
    )
    
    # Load model
    logger.info(f"Loading model: {config.model.name}")
    model = BaseModel(
        model_name=config.model.name,
        device=config.model.device,
        load_in_8bit=config.model.load_in_8bit,
        load_in_4bit=config.model.load_in_4bit,
        cache_dir=config.model.cache_dir,
    )
    
    # Initialize trainer
    trainer = AZRTrainer(config, model, accelerator)
    
    # Resume from checkpoint if specified
    if args.resume:
        logger.info(f"Resuming from checkpoint: {args.resume}")
        trainer.load_checkpoint(args.resume)
    
    # Start training
    try:
        final_metrics = trainer.train()
        logger.info(f"Training completed successfully: {final_metrics}")
        
        # Save final model
        final_model_path = Path(config.training.checkpoint_dir) / "final_model"
        model.save_model(str(final_model_path))
        logger.info(f"Final model saved to {final_model_path}")
        
        return final_metrics
        
    except Exception as e:
        logger.error(f"Training failed: {str(e)}")
        raise


if __name__ == "__main__":
    main()