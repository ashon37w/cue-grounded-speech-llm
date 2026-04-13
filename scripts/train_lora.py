#!/usr/bin/env python3
"""Enhanced LoRA training script with checkpointing and scheduling support."""
import argparse
import logging
import sys
from pathlib import Path

import yaml

from cue_speech.train.collator import TrainingCollator
from cue_speech.train.config import TrainConfig
from cue_speech.train.trainer import CueSpeechTrainer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command line arguments.

    Returns:
        Parsed arguments
    """
    parser = argparse.ArgumentParser(
        description="Train LoRA adapter for cue-grounded speech model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Training data
    parser.add_argument(
        "--train-path",
        type=str,
        default="data/processed/public_train_with_cues.jsonl",
        help="Path to training data JSONL file",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/checkpoints",
        help="Directory to save checkpoints",
    )

    # Model configuration
    parser.add_argument(
        "--model-id",
        type=str,
        default="Qwen/Qwen2-Audio-7B-Instruct",
        help="HuggingFace model identifier",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        choices=["float32", "float16", "bfloat16"],
        default="bfloat16",
        help="Model dtype",
    )

    # LoRA configuration
    parser.add_argument(
        "--lora-r",
        type=int,
        default=8,
        help="LoRA attention dimension (rank)",
    )
    parser.add_argument(
        "--lora-alpha",
        type=int,
        default=16,
        help="LoRA alpha parameter",
    )

    # Training hyperparameters
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=2e-4,
        help="Initial learning rate",
    )
    parser.add_argument(
        "--num-epochs",
        type=int,
        default=1,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--per-device-batch-size",
        type=int,
        default=1,
        help="Batch size per device",
    )
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=8,
        help="Gradient accumulation steps",
    )
    parser.add_argument(
        "--max-grad-norm",
        type=float,
        default=1.0,
        help="Maximum gradient norm for clipping",
    )

    # Learning rate scheduling
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=100,
        help="Number of warmup steps",
    )
    parser.add_argument(
        "--lr-scheduler",
        type=str,
        choices=["linear", "cosine", "constant"],
        default="linear",
        help="Learning rate scheduler type",
    )

    # Checkpointing
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=None,
        help="Resume from checkpoint directory",
    )
    parser.add_argument(
        "--save-steps",
        type=int,
        default=500,
        help="Save checkpoint every N steps",
    )
    parser.add_argument(
        "--logging-steps",
        type=int,
        default=10,
        help="Log every N steps",
    )

    # Data processing
    parser.add_argument(
        "--transcript-dropout-prob",
        type=float,
        default=0.3,
        help="Probability of dropping transcript (for ablation)",
    )
    parser.add_argument(
        "--include-cues",
        action="store_true",
        default=True,
        help="Include cue tokens in prompts",
    )
    parser.add_argument(
        "--no-include-cues",
        action="store_false",
        dest="include_cues",
        help="Exclude cue tokens from prompts",
    )

    # Memory optimization
    parser.add_argument(
        "--use-8bit",
        action="store_true",
        help="Use 8-bit quantization to save memory",
    )
    parser.add_argument(
        "--use-4bit",
        action="store_true",
        help="Use 4-bit quantization to save memory",
    )

    # Configuration file
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config file (overrides CLI args)",
    )

    return parser.parse_args()


def load_config_from_file(config_path: str) -> dict:
    """Load configuration from YAML file.

    Args:
        config_path: Path to YAML config file

    Returns:
        Configuration dictionary
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def merge_configs(file_config: dict, cli_args: argparse.Namespace) -> TrainConfig:
    """Merge file config with CLI arguments.

    CLI arguments take precedence over file config.

    Args:
        file_config: Configuration from YAML file
        cli_args: Parsed CLI arguments

    Returns:
        Merged TrainConfig
    """
    # Start with file config
    merged = file_config.copy() if file_config else {}

    # Override with CLI arguments
    cli_overrides = {
        "model_id": cli_args.model_id,
        "lora_r": cli_args.lora_r,
        "lora_alpha": cli_args.lora_alpha,
        "learning_rate": cli_args.learning_rate,
        "num_epochs": cli_args.num_epochs,
        "per_device_batch_size": cli_args.per_device_batch_size,
        "gradient_accumulation_steps": cli_args.gradient_accumulation_steps,
        "transcript_dropout_prob": cli_args.transcript_dropout_prob,
        "include_cues": cli_args.include_cues,
    }

    # Only update if CLI arg differs from default (to preserve file config)
    for key, value in cli_overrides.items():
        if getattr(cli_args, key) != parse_args().__dict__.get(key):
            merged[key] = value
        elif key not in merged:
            merged[key] = value

    return TrainConfig.model_validate(merged)


def main() -> None:
    """Main training entry point."""
    args = parse_args()

    # Load config from file if provided
    file_config = {}
    if args.config:
        try:
            file_config = load_config_from_file(args.config)
            logger.info(f"Loaded config from {args.config}")
        except Exception as e:
            logger.error(f"Failed to load config: {e}")
            sys.exit(1)

    # Create training config
    try:
        config = merge_configs(file_config, args)
    except Exception as e:
        logger.error(f"Invalid configuration: {e}")
        sys.exit(1)

    # Validate paths
    train_path = Path(args.train_path)
    if not train_path.exists():
        logger.error(f"Training data not found: {train_path}")
        sys.exit(1)

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Log configuration
    logger.info("=" * 60)
    logger.info("Training Configuration")
    logger.info("=" * 60)
    logger.info(f"Model: {config.model_id}")
    logger.info(f"LoRA r: {config.lora_r}, alpha: {config.lora_alpha}")
    logger.info(f"Learning rate: {config.learning_rate}")
    logger.info(f"Epochs: {config.num_epochs}")
    logger.info(f"Batch size: {config.per_device_batch_size}")
    logger.info(f"Gradient accumulation: {config.gradient_accumulation_steps}")
    logger.info(f"Output directory: {output_dir}")
    if args.checkpoint_dir:
        logger.info(f"Resuming from: {args.checkpoint_dir}")
    logger.info("=" * 60)

    # Create collator
    collator = TrainingCollator(
        transcript_dropout_prob=config.transcript_dropout_prob,
        include_cues=config.include_cues,
    )

    # Create trainer
    trainer = CueSpeechTrainer(
        config=config,
        output_dir=str(output_dir),
        checkpoint_dir=args.checkpoint_dir,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_grad_norm=args.max_grad_norm,
        warmup_steps=args.warmup_steps,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
    )

    # Train
    try:
        logger.info("Starting training...")
        results = trainer.train(
            train_path=str(train_path),
            num_epochs=config.num_epochs,
            collator=collator,
        )

        logger.info("=" * 60)
        logger.info("Training Complete!")
        logger.info("=" * 60)
        logger.info(f"Total steps: {results.get('num_steps', 0)}")
        logger.info(f"Final loss: {results.get('final_loss', 0):.4f}")
        logger.info(f"Checkpoint saved to: {results.get('checkpoint_path', output_dir)}")
        logger.info("=" * 60)

    except KeyboardInterrupt:
        logger.info("\nTraining interrupted by user")
        # Save emergency checkpoint
        emergency_path = trainer.save_checkpoint("emergency-interrupt")
        logger.info(f"Emergency checkpoint saved to: {emergency_path}")
        sys.exit(130)

    except Exception as e:
        logger.error(f"Training failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
