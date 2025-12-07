#!/usr/bin/env python
"""Training script for vapor pressure GNN model."""

import argparse
import sys
from pathlib import Path
import torch
from torch_geometric.loader import DataLoader
from loguru import logger

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from vapor_pressure_gnn import (
    VaporPressureGNN,
    VaporPressureDataset,
    Trainer,
    ModelConfig,
    TrainingConfig,
    DataConfig,
    load_model_config,
    load_training_config,
    load_data_config,
)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train vapor pressure GNN model"
    )

    parser.add_argument(
        "--model-config",
        type=str,
        default="configs/model.yaml",
        help="Path to model configuration file",
    )

    parser.add_argument(
        "--training-config",
        type=str,
        default="configs/training.yaml",
        help="Path to training configuration file",
    )

    parser.add_argument(
        "--data-config",
        type=str,
        default="configs/data.yaml",
        help="Path to data configuration file",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="checkpoints",
        help="Directory to save checkpoints",
    )

    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume from",
    )

    parser.add_argument(
        "--force-reload",
        action="store_true",
        help="Force reprocessing of dataset",
    )

    return parser.parse_args()


def setup_logging(output_dir: str):
    """Setup logging configuration."""
    log_dir = Path(output_dir) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    log_file = log_dir / "train.log"

    logger.add(
        log_file,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}",
        level="INFO",
    )

    logger.info("=" * 80)
    logger.info("Vapor Pressure GNN Training")
    logger.info("=" * 80)


def main():
    """Main training function."""
    args = parse_args()

    # Setup output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Setup logging
    setup_logging(str(output_dir))

    # Log arguments
    logger.info("Arguments:")
    for arg, value in vars(args).items():
        logger.info(f"  {arg}: {value}")

    # Load configurations
    logger.info("\nLoading configurations...")
    model_config = load_model_config(args.model_config)
    training_config = load_training_config(args.training_config)
    data_config = load_data_config(args.data_config)

    # Set random seed for reproducibility
    torch.manual_seed(training_config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(training_config.seed)

    logger.info(f"Random seed: {training_config.seed}")

    # Create datasets
    logger.info("\nCreating datasets...")

    train_dataset = VaporPressureDataset(
        root=data_config.paths.processed_dir,
        vp_file=data_config.paths.vapor_pressure,
        tc_file=data_config.paths.critical_temperature,
        pc_file=data_config.paths.critical_pressure,
        split="train",
        train_frac=data_config.split.train,
        val_frac=data_config.split.val,
        test_frac=data_config.split.test,
        random_seed=data_config.split.random_seed,
        vp_columns=data_config.columns.vapor_pressure,
        tc_columns=data_config.columns.critical_temperature,
        pc_columns=data_config.columns.critical_pressure,
        force_reload=args.force_reload,
    )

    val_dataset = VaporPressureDataset(
        root=data_config.paths.processed_dir,
        vp_file=data_config.paths.vapor_pressure,
        tc_file=data_config.paths.critical_temperature,
        pc_file=data_config.paths.critical_pressure,
        split="val",
        train_frac=data_config.split.train,
        val_frac=data_config.split.val,
        test_frac=data_config.split.test,
        random_seed=data_config.split.random_seed,
        vp_columns=data_config.columns.vapor_pressure,
        tc_columns=data_config.columns.critical_temperature,
        pc_columns=data_config.columns.critical_pressure,
    )

    logger.info(f"Train dataset: {len(train_dataset)} samples")
    logger.info(f"Val dataset: {len(val_dataset)} samples")

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=training_config.batch_size,
        shuffle=data_config.dataloader.shuffle_train,
        num_workers=data_config.dataloader.num_workers,
        pin_memory=data_config.dataloader.pin_memory,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=training_config.batch_size,
        shuffle=data_config.dataloader.shuffle_val,
        num_workers=data_config.dataloader.num_workers,
        pin_memory=data_config.dataloader.pin_memory,
    )

    logger.info(f"Train batches: {len(train_loader)}")
    logger.info(f"Val batches: {len(val_loader)}")

    # Create model
    logger.info("\nCreating model...")
    model = VaporPressureGNN(model_config)

    logger.info(f"Model parameters: {model.count_parameters():,}")
    logger.info(f"\n{model.get_model_summary()}")

    # Create trainer
    logger.info("\nCreating trainer...")
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=training_config,
        checkpoint_dir=str(output_dir),
    )

    # Resume from checkpoint if specified
    if args.resume:
        logger.info(f"\nResuming from checkpoint: {args.resume}")
        from vapor_pressure_gnn.utils.checkpoint import load_checkpoint

        metadata = load_checkpoint(
            args.resume,
            model=trainer.model,
            optimizer=trainer.optimizer,
            scheduler=trainer.scheduler,
            device=training_config.device,
        )
        logger.info(f"Resumed from epoch {metadata['epoch']}")

    # Train model
    logger.info("\nStarting training...")
    history = trainer.train()

    logger.info("\nTraining complete!")
    logger.info(f"Best validation loss: {min(history['val_loss']):.4f}")
    logger.info(f"Checkpoints saved to: {output_dir}")


if __name__ == "__main__":
    main()
