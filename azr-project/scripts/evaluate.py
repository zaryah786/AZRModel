#!/usr/bin/env python3
"""Evaluation script for AZR."""

import argparse
from pathlib import Path

from azr.config import AZRConfig
from azr.models import BaseModel
from azr.evaluation import AZREvaluator
from azr.utils import setup_logging, get_logger


def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description="Evaluate AZR model")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Config file path")
    parser.add_argument("--checkpoint", type=str, required=True, help="Model checkpoint path")
    parser.add_argument("--output", type=str, help="Output file for results")
    
    args = parser.parse_args()
    
    # Load configuration
    config = AZRConfig.from_yaml(args.config)
    
    # Setup logging
    setup_logging(config.log_level)
    logger = get_logger(__name__)
    
    logger.info("Starting AZR evaluation")
    
    # Load model
    model = BaseModel(
        model_name=config.model.name,
        device=config.model.device,
        cache_dir=config.model.cache_dir,
    )
    
    # Load checkpoint
    model.load_checkpoint(args.checkpoint)
    
    # Run evaluation
    evaluator = AZREvaluator(config.evaluation)
    results = evaluator.evaluate(model)
    
    # Save results
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        evaluator.save_results(results, args.output)
    
    logger.info(f"Evaluation completed: {results}")
    return results


if __name__ == "__main__":
    main()