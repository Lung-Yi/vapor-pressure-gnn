"""Training loop manager for vapor pressure GNN."""

from typing import Dict, List, Optional, Tuple
from pathlib import Path
import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR, StepLR
from torch_geometric.loader import DataLoader
from loguru import logger
from tqdm import tqdm

from ..models import VaporPressureGNN
from ..utils.config import TrainingConfig
from ..utils.checkpoint import CheckpointManager
from .losses import MultiTaskLoss
from .metrics import MetricsTracker, compute_task_metrics


class EarlyStopping:
    """Early stopping handler.

    Args:
        patience: Number of epochs to wait before stopping
        min_delta: Minimum change to qualify as improvement
        mode: 'min' or 'max' for metric optimization
    """

    def __init__(
        self,
        patience: int = 20,
        min_delta: float = 0.0001,
        mode: str = 'min',
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode

        if mode == 'min':
            self.best_value = float('inf')
            self.is_better = lambda new, best: new < best - min_delta
        elif mode == 'max':
            self.best_value = float('-inf')
            self.is_better = lambda new, best: new > best + min_delta
        else:
            raise ValueError(f"Invalid mode: {mode}")

        self.counter = 0
        self.should_stop = False

    def step(self, metric_value: float) -> bool:
        """Update early stopping state.

        Args:
            metric_value: Current metric value

        Returns:
            True if training should stop, False otherwise
        """
        if self.is_better(metric_value, self.best_value):
            self.best_value = metric_value
            self.counter = 0
            self.should_stop = False
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
                logger.info(
                    f"Early stopping triggered after {self.counter} epochs "
                    f"without improvement"
                )

        return self.should_stop


class Trainer:
    """Training loop manager for vapor pressure GNN.

    Args:
        model: VaporPressureGNN model
        train_loader: Training data loader
        val_loader: Validation data loader
        config: Training configuration
        checkpoint_dir: Directory to save checkpoints
    """

    def __init__(
        self,
        model: VaporPressureGNN,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: TrainingConfig,
        checkpoint_dir: str = "checkpoints",
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config

        # Setup device
        self.device = torch.device(config.device)
        self.model.to(self.device)

        logger.info(f"Using device: {self.device}")

        # Setup optimizer
        self.optimizer = self._create_optimizer()

        # Setup learning rate scheduler
        self.scheduler = self._create_scheduler()

        # Setup loss function
        self.criterion = MultiTaskLoss(
            weight_tc=config.loss.weight_tc,
            weight_pc=config.loss.weight_pc,
            weight_vp=config.loss.weight_vp,
        )

        # Setup checkpoint manager
        self.checkpoint_manager = CheckpointManager(
            checkpoint_dir=checkpoint_dir,
            monitor=config.checkpoint.monitor,
            mode=config.checkpoint.mode,
            save_best_only=config.checkpoint.save_best_only,
            save_last=config.checkpoint.save_last,
        )

        # Setup early stopping
        if config.early_stopping.enabled:
            self.early_stopping = EarlyStopping(
                patience=config.early_stopping.patience,
                min_delta=config.early_stopping.min_delta,
                mode=config.checkpoint.mode,
            )
        else:
            self.early_stopping = None

        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_metrics': [],
            'val_metrics': [],
            'lr': [],
        }

        self.current_epoch = 0

    def _create_optimizer(self) -> Optimizer:
        """Create optimizer from config."""
        opt_config = self.config.optimizer

        if opt_config.type == 'adam':
            optimizer = torch.optim.Adam(
                self.model.parameters(),
                lr=self.config.learning_rate,
                betas=(opt_config.beta1, opt_config.beta2),
                eps=opt_config.eps,
                weight_decay=self.config.weight_decay,
            )
        elif opt_config.type == 'adamw':
            optimizer = torch.optim.AdamW(
                self.model.parameters(),
                lr=self.config.learning_rate,
                betas=(opt_config.beta1, opt_config.beta2),
                eps=opt_config.eps,
                weight_decay=self.config.weight_decay,
            )
        elif opt_config.type == 'sgd':
            optimizer = torch.optim.SGD(
                self.model.parameters(),
                lr=self.config.learning_rate,
                momentum=0.9,
                weight_decay=self.config.weight_decay,
            )
        else:
            raise ValueError(f"Unsupported optimizer: {opt_config.type}")

        logger.info(f"Created optimizer: {opt_config.type}")
        return optimizer

    def _create_scheduler(self) -> Optional[object]:
        """Create learning rate scheduler from config."""
        sched_config = self.config.scheduler

        if sched_config.type == 'reduce_on_plateau':
            scheduler = ReduceLROnPlateau(
                self.optimizer,
                mode=self.config.checkpoint.mode,
                factor=sched_config.factor,
                patience=sched_config.patience,
                min_lr=sched_config.min_lr,
            )
        elif sched_config.type == 'cosine':
            scheduler = CosineAnnealingLR(
                self.optimizer,
                T_max=self.config.num_epochs,
                eta_min=sched_config.min_lr,
            )
        elif sched_config.type == 'step':
            scheduler = StepLR(
                self.optimizer,
                step_size=10,
                gamma=sched_config.factor,
            )
        else:
            logger.warning(f"Unknown scheduler type: {sched_config.type}, using None")
            return None

        logger.info(f"Created scheduler: {sched_config.type}")
        return scheduler

    def train_epoch(self) -> Dict[str, float]:
        """Run one training epoch.

        Returns:
            Dictionary of training metrics
        """
        self.model.train()
        metrics_tracker = MetricsTracker()

        total_loss = 0.0
        num_batches = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch + 1}")

        for batch_idx, batch in enumerate(pbar):
            # Move batch to device
            batch = batch.to(self.device)

            # Zero gradients
            self.optimizer.zero_grad()

            # Forward pass
            outputs = self.model(
                batch.x,
                batch.edge_index,
                batch.edge_attr,
                batch.batch,
                batch.temperature.squeeze(),
            )

            # Compute loss
            loss_dict = self.criterion(
                pred_tc=outputs['critical_temp'],
                true_tc=batch.critical_temp.squeeze(),
                pred_pc=outputs['critical_pressure'],
                true_pc=batch.critical_pressure.squeeze(),
                pred_vp=outputs['vapor_pressure'],
                true_vp=batch.vapor_pressure.squeeze(),
                has_tc=batch.has_tc.squeeze(),
                has_pc=batch.has_pc.squeeze(),
            )

            loss = loss_dict['total']

            # Backward pass
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            # Optimizer step
            self.optimizer.step()

            # Track metrics
            metrics_tracker.update(
                pred_tc=outputs['critical_temp'],
                true_tc=batch.critical_temp.squeeze(),
                pred_pc=outputs['critical_pressure'],
                true_pc=batch.critical_pressure.squeeze(),
                pred_vp=outputs['vapor_pressure'],
                true_vp=batch.vapor_pressure.squeeze(),
                has_tc=batch.has_tc.squeeze(),
                has_pc=batch.has_pc.squeeze(),
            )

            total_loss += loss.item()
            num_batches += 1

            # Update progress bar
            if (batch_idx + 1) % self.config.logging.log_interval == 0:
                pbar.set_postfix({'loss': f"{loss.item():.4f}"})

        # Compute epoch metrics
        avg_loss = total_loss / num_batches
        metrics = metrics_tracker.compute()
        metrics['loss'] = avg_loss

        return metrics

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Run validation.

        Returns:
            Dictionary of validation metrics
        """
        self.model.eval()
        metrics_tracker = MetricsTracker()

        total_loss = 0.0
        num_batches = 0

        for batch in tqdm(self.val_loader, desc="Validation"):
            # Move batch to device
            batch = batch.to(self.device)

            # Forward pass
            outputs = self.model(
                batch.x,
                batch.edge_index,
                batch.edge_attr,
                batch.batch,
                batch.temperature.squeeze(),
            )

            # Compute loss
            loss_dict = self.criterion(
                pred_tc=outputs['critical_temp'],
                true_tc=batch.critical_temp.squeeze(),
                pred_pc=outputs['critical_pressure'],
                true_pc=batch.critical_pressure.squeeze(),
                pred_vp=outputs['vapor_pressure'],
                true_vp=batch.vapor_pressure.squeeze(),
                has_tc=batch.has_tc.squeeze(),
                has_pc=batch.has_pc.squeeze(),
            )

            loss = loss_dict['total']

            # Track metrics
            metrics_tracker.update(
                pred_tc=outputs['critical_temp'],
                true_tc=batch.critical_temp.squeeze(),
                pred_pc=outputs['critical_pressure'],
                true_pc=batch.critical_pressure.squeeze(),
                pred_vp=outputs['vapor_pressure'],
                true_vp=batch.vapor_pressure.squeeze(),
                has_tc=batch.has_tc.squeeze(),
                has_pc=batch.has_pc.squeeze(),
            )

            total_loss += loss.item()
            num_batches += 1

        # Compute validation metrics
        avg_loss = total_loss / num_batches
        metrics = metrics_tracker.compute()
        metrics['loss'] = avg_loss

        return metrics

    def train(self) -> Dict[str, List[float]]:
        """Full training loop.

        Returns:
            Training history
        """
        logger.info("Starting training...")
        logger.info(f"Num epochs: {self.config.num_epochs}")
        logger.info(f"Train batches: {len(self.train_loader)}")
        logger.info(f"Val batches: {len(self.val_loader)}")

        for epoch in range(self.config.num_epochs):
            self.current_epoch = epoch

            # Train epoch
            train_metrics = self.train_epoch()

            # Validate
            val_metrics = self.validate()

            # Update learning rate
            if self.scheduler is not None:
                if isinstance(self.scheduler, ReduceLROnPlateau):
                    self.scheduler.step(val_metrics['loss'])
                else:
                    self.scheduler.step()

            # Get current learning rate
            current_lr = self.optimizer.param_groups[0]['lr']

            # Log metrics
            logger.info(f"\nEpoch {epoch + 1}/{self.config.num_epochs}")
            logger.info(f"  LR: {current_lr:.6f}")
            logger.info(f"  Train Loss: {train_metrics['loss']:.4f}")
            logger.info(f"  Val Loss: {val_metrics['loss']:.4f}")
            logger.info(f"  Train VP MAE: {train_metrics.get('vp_mae', float('nan')):.4f}")
            logger.info(f"  Val VP MAE: {val_metrics.get('vp_mae', float('nan')):.4f}")
            logger.info(f"  Train Tc MAE: {train_metrics.get('tc_mae', float('nan')):.4f}")
            logger.info(f"  Val Tc MAE: {val_metrics.get('tc_mae', float('nan')):.4f}")
            logger.info(f"  Train Pc MAE: {train_metrics.get('pc_mae', float('nan')):.4f}")
            logger.info(f"  Val Pc MAE: {val_metrics.get('pc_mae', float('nan')):.4f}")

            # Update history
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['train_metrics'].append(train_metrics)
            self.history['val_metrics'].append(val_metrics)
            self.history['lr'].append(current_lr)

            # Save checkpoint
            save_metrics = {
                'train_loss': train_metrics['loss'],
                'val_loss': val_metrics['loss'],
                **{f'train_{k}': v for k, v in train_metrics.items()},
                **{f'val_{k}': v for k, v in val_metrics.items()},
            }

            self.checkpoint_manager.save(
                self.model,
                self.optimizer,
                self.scheduler,
                epoch + 1,
                save_metrics,
            )

            # Early stopping
            if self.early_stopping is not None:
                should_stop = self.early_stopping.step(val_metrics['loss'])
                if should_stop:
                    logger.info(f"Early stopping at epoch {epoch + 1}")
                    break

        logger.info("Training complete!")
        return self.history
