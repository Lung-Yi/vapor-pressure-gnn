"""Model checkpoint utilities."""

from typing import Dict, Optional, Any
from pathlib import Path
import torch
import torch.nn as nn
from loguru import logger


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[Any],
    epoch: int,
    path: str,
    metrics: Optional[Dict[str, float]] = None,
    **kwargs
) -> None:
    """Save model checkpoint.

    Args:
        model: Model to save
        optimizer: Optimizer state
        scheduler: Learning rate scheduler state (optional)
        epoch: Current epoch number
        path: Path to save checkpoint
        metrics: Dictionary of metrics to save
        **kwargs: Additional data to save
    """
    path_obj = Path(path)
    path_obj.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': metrics or {},
    }

    if scheduler is not None:
        checkpoint['scheduler_state_dict'] = scheduler.state_dict()

    # Add any additional kwargs
    checkpoint.update(kwargs)

    torch.save(checkpoint, path)
    logger.info(f"Saved checkpoint to {path}")


def load_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """Load model checkpoint.

    Args:
        path: Path to checkpoint file
        model: Model to load weights into
        optimizer: Optimizer to load state into (optional)
        scheduler: Scheduler to load state into (optional)
        device: Device to load checkpoint to

    Returns:
        Dictionary containing checkpoint metadata

    Raises:
        FileNotFoundError: If checkpoint file doesn't exist
    """
    path_obj = Path(path)

    if not path_obj.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    logger.info(f"Loading checkpoint from {path}")

    # Load checkpoint
    if device is None:
        checkpoint = torch.load(path)
    else:
        checkpoint = torch.load(path, map_location=device)

    # Load model weights
    model.load_state_dict(checkpoint['model_state_dict'])
    logger.info("Loaded model weights")

    # Load optimizer state if provided
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        logger.info("Loaded optimizer state")

    # Load scheduler state if provided
    if scheduler is not None and 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        logger.info("Loaded scheduler state")

    # Extract metadata
    metadata = {
        'epoch': checkpoint.get('epoch', 0),
        'metrics': checkpoint.get('metrics', {}),
    }

    logger.info(f"Checkpoint from epoch {metadata['epoch']}")

    return metadata


class CheckpointManager:
    """Manage model checkpointing with best model tracking.

    Args:
        checkpoint_dir: Directory to save checkpoints
        monitor: Metric name to monitor for best model
        mode: 'min' or 'max' for metric optimization
        save_best_only: Only save best model
        save_last: Always save last model
    """

    def __init__(
        self,
        checkpoint_dir: str,
        monitor: str = 'val_loss',
        mode: str = 'min',
        save_best_only: bool = False,
        save_last: bool = True,
    ):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.monitor = monitor
        self.mode = mode
        self.save_best_only = save_best_only
        self.save_last = save_last

        # Track best metric value
        if mode == 'min':
            self.best_value = float('inf')
            self.is_better = lambda new, best: new < best
        elif mode == 'max':
            self.best_value = float('-inf')
            self.is_better = lambda new, best: new > best
        else:
            raise ValueError(f"Invalid mode: {mode}. Must be 'min' or 'max'")

        logger.info(
            f"Initialized CheckpointManager: monitor={monitor}, mode={mode}, "
            f"dir={checkpoint_dir}"
        )

    def save(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[Any],
        epoch: int,
        metrics: Dict[str, float],
    ) -> bool:
        """Save checkpoint if criteria are met.

        Args:
            model: Model to save
            optimizer: Optimizer state
            scheduler: Scheduler state
            epoch: Current epoch
            metrics: Dictionary of metrics

        Returns:
            True if checkpoint was saved, False otherwise
        """
        current_value = metrics.get(self.monitor)

        if current_value is None:
            logger.warning(
                f"Monitored metric '{self.monitor}' not found in metrics. "
                f"Available metrics: {list(metrics.keys())}"
            )
            return False

        # Check if this is the best model so far
        is_best = self.is_better(current_value, self.best_value)

        if is_best:
            self.best_value = current_value
            logger.info(
                f"New best {self.monitor}: {current_value:.6f} "
                f"(epoch {epoch})"
            )

        # Save based on criteria
        saved = False

        if is_best:
            # Save best model
            best_path = self.checkpoint_dir / "best_model.pt"
            save_checkpoint(
                model, optimizer, scheduler, epoch, str(best_path),
                metrics=metrics, is_best=True
            )
            saved = True

        if self.save_last:
            # Save last model
            last_path = self.checkpoint_dir / "last_model.pt"
            save_checkpoint(
                model, optimizer, scheduler, epoch, str(last_path),
                metrics=metrics, is_best=False
            )
            saved = True

        if not self.save_best_only and not is_best:
            # Save epoch checkpoint
            epoch_path = self.checkpoint_dir / f"checkpoint_epoch_{epoch}.pt"
            save_checkpoint(
                model, optimizer, scheduler, epoch, str(epoch_path),
                metrics=metrics, is_best=False
            )
            saved = True

        return saved

    def load_best(
        self,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        device: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Load best model checkpoint.

        Args:
            model: Model to load weights into
            optimizer: Optimizer to load state (optional)
            scheduler: Scheduler to load state (optional)
            device: Device to load to

        Returns:
            Checkpoint metadata
        """
        best_path = self.checkpoint_dir / "best_model.pt"
        return load_checkpoint(str(best_path), model, optimizer, scheduler, device)

    def load_last(
        self,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        device: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Load last model checkpoint.

        Args:
            model: Model to load weights into
            optimizer: Optimizer to load state (optional)
            scheduler: Scheduler to load state (optional)
            device: Device to load to

        Returns:
            Checkpoint metadata
        """
        last_path = self.checkpoint_dir / "last_model.pt"
        return load_checkpoint(str(last_path), model, optimizer, scheduler, device)
