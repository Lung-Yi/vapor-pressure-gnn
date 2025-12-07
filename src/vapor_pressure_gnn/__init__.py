"""Vapor Pressure GNN: Graph Neural Network for vapor pressure prediction."""

__version__ = "0.1.0"

# Core model
from .models import VaporPressureGNN

# Data processing
from .data import (
    VaporPressureDataset,
    VaporPressureData,
    MolecularFeaturizer,
    load_vapor_pressure_data,
    load_critical_temp_data,
)

# Configuration
from .utils import (
    ModelConfig,
    TrainingConfig,
    DataConfig,
    load_model_config,
    load_training_config,
    load_data_config,
    load_checkpoint,
    save_checkpoint,
)

# Training
from .training import Trainer, MultiTaskLoss


def load_model(checkpoint_path: str, device: str = "cpu") -> VaporPressureGNN:
    """Load a trained model from checkpoint.

    Args:
        checkpoint_path: Path to checkpoint file
        device: Device to load model on ('cpu', 'cuda', 'mps')

    Returns:
        Loaded VaporPressureGNN model in eval mode

    Example:
        >>> model = load_model("checkpoints/best_model.pt")
        >>> result = model.predict("CCO", 298.15)
    """
    import torch

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Extract model config if saved, otherwise use defaults
    # For now, we'll need to reconstruct config from model state
    # In a production system, we'd save the config in the checkpoint
    from .utils.config import ModelConfig

    config = ModelConfig()  # Use default config

    # Create model
    model = VaporPressureGNN(config)

    # Load weights
    model.load_state_dict(checkpoint['model_state_dict'])

    # Set to eval mode
    model.eval()

    # Move to device
    model.to(device)

    return model


__all__ = [
    # Version
    "__version__",
    # Core model
    "VaporPressureGNN",
    # Data
    "VaporPressureDataset",
    "VaporPressureData",
    "MolecularFeaturizer",
    "load_vapor_pressure_data",
    "load_critical_temp_data",
    # Config
    "ModelConfig",
    "TrainingConfig",
    "DataConfig",
    "load_model_config",
    "load_training_config",
    "load_data_config",
    "load_checkpoint",
    "save_checkpoint",
    # Training
    "Trainer",
    "MultiTaskLoss",
    # Utilities
    "load_model",
]
