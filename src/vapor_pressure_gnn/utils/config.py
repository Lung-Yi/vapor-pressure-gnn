"""Configuration loading utilities."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Any, Optional, Literal
import yaml


@dataclass
class EncoderConfig:
    """GNN Encoder configuration."""
    hidden_dim: int = 256
    num_layers: int = 4
    gnn_type: Literal["gin", "gat", "gcn"] = "gin"
    dropout: float = 0.1
    pooling: Literal["sum", "mean", "max"] = "sum"


@dataclass
class WagnerHeadConfig:
    """Wagner parameter head configuration."""
    hidden_dim: int = 128


@dataclass
class TcHeadConfig:
    """Critical temperature head configuration."""
    hidden_dim: int = 128
    tc_min: float = 100.0


@dataclass
class PcHeadConfig:
    """Critical pressure head configuration."""
    hidden_dim: int = 128


@dataclass
class WagnerEquationConfig:
    """Wagner equation configuration."""
    eps: float = 1e-6


@dataclass
class ModelConfig:
    """Model architecture configuration."""
    atom_dim: int = 31
    bond_dim: int = 12
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    wagner_head: WagnerHeadConfig = field(default_factory=WagnerHeadConfig)
    tc_head: TcHeadConfig = field(default_factory=TcHeadConfig)
    pc_head: PcHeadConfig = field(default_factory=PcHeadConfig)
    wagner: WagnerEquationConfig = field(default_factory=WagnerEquationConfig)

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "ModelConfig":
        """Create ModelConfig from dictionary."""
        encoder = EncoderConfig(**config_dict.get("encoder", {}))
        wagner_head = WagnerHeadConfig(**config_dict.get("wagner_head", {}))
        tc_head = TcHeadConfig(**config_dict.get("tc_head", {}))
        pc_head = PcHeadConfig(**config_dict.get("pc_head", {}))
        wagner = WagnerEquationConfig(**config_dict.get("wagner", {}))

        return cls(
            atom_dim=config_dict.get("atom_dim", 31),
            bond_dim=config_dict.get("bond_dim", 12),
            encoder=encoder,
            wagner_head=wagner_head,
            tc_head=tc_head,
            pc_head=pc_head,
            wagner=wagner
        )


@dataclass
class OptimizerConfig:
    """Optimizer configuration."""
    type: Literal["adam", "adamw", "sgd"] = "adam"
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8


@dataclass
class SchedulerConfig:
    """Learning rate scheduler configuration."""
    type: Literal["reduce_on_plateau", "cosine", "step"] = "reduce_on_plateau"
    factor: float = 0.5
    patience: int = 10
    min_lr: float = 1e-6


@dataclass
class LossConfig:
    """Loss function configuration."""
    weight_tc: float = 1.0
    weight_pc: float = 1.0
    weight_vp: float = 1.0


@dataclass
class EarlyStoppingConfig:
    """Early stopping configuration."""
    enabled: bool = True
    patience: int = 20
    min_delta: float = 0.0001


@dataclass
class LoggingConfig:
    """Logging configuration."""
    log_interval: int = 10
    log_dir: str = "logs"
    save_interval: int = 5


@dataclass
class CheckpointConfig:
    """Checkpointing configuration."""
    save_best_only: bool = True
    save_last: bool = True
    monitor: str = "val_loss"
    mode: Literal["min", "max"] = "min"


@dataclass
class TrainingConfig:
    """Training configuration."""
    batch_size: int = 64
    num_epochs: int = 100
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    early_stopping: EarlyStoppingConfig = field(default_factory=EarlyStoppingConfig)
    device: Literal["cuda", "cpu", "mps"] = "cuda"
    seed: int = 42
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "TrainingConfig":
        """Create TrainingConfig from dictionary."""
        optimizer = OptimizerConfig(**config_dict.get("optimizer", {}))
        scheduler = SchedulerConfig(**config_dict.get("scheduler", {}))
        loss = LossConfig(**config_dict.get("loss", {}))
        early_stopping = EarlyStoppingConfig(**config_dict.get("early_stopping", {}))
        logging_cfg = LoggingConfig(**config_dict.get("logging", {}))
        checkpoint = CheckpointConfig(**config_dict.get("checkpoint", {}))

        return cls(
            batch_size=config_dict.get("batch_size", 64),
            num_epochs=config_dict.get("num_epochs", 100),
            learning_rate=config_dict.get("learning_rate", 0.001),
            weight_decay=config_dict.get("weight_decay", 0.0001),
            optimizer=optimizer,
            scheduler=scheduler,
            loss=loss,
            early_stopping=early_stopping,
            device=config_dict.get("device", "cuda"),
            seed=config_dict.get("seed", 42),
            logging=logging_cfg,
            checkpoint=checkpoint
        )


@dataclass
class PathsConfig:
    """Data paths configuration."""
    vapor_pressure: str = "data/vapor_pressure.csv"
    critical_temperature: str = "data/critical_temperature.csv"
    critical_pressure: str = "data/critical_pressure.csv"
    processed_dir: str = "data/processed"


@dataclass
class SplitConfig:
    """Data split configuration."""
    train: float = 0.8
    val: float = 0.1
    test: float = 0.1
    random_seed: int = 42


@dataclass
class ColumnsConfig:
    """Column names configuration."""
    vapor_pressure: Dict[str, str] = field(default_factory=lambda: {
        "smiles": "smiles",
        "temperature": "temperature",
        "vapor_pressure": "vapor_pressure"
    })
    critical_temperature: Dict[str, str] = field(default_factory=lambda: {
        "smiles": "smiles",
        "critical_temperature": "critical_temperature"
    })
    critical_pressure: Dict[str, str] = field(default_factory=lambda: {
        "smiles": "smiles",
        "critical_pressure": "critical_pressure"
    })


@dataclass
class PreprocessingConfig:
    """Preprocessing configuration."""
    canonicalize_smiles: bool = True
    remove_duplicates: bool = True
    remove_invalid_smiles: bool = True
    log_statistics: bool = True


@dataclass
class DataLoaderConfig:
    """DataLoader configuration."""
    num_workers: int = 4
    pin_memory: bool = True
    persistent_workers: bool = False
    shuffle_train: bool = True
    shuffle_val: bool = False
    shuffle_test: bool = False


@dataclass
class DataConfig:
    """Data configuration."""
    paths: PathsConfig = field(default_factory=PathsConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    columns: ColumnsConfig = field(default_factory=ColumnsConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    dataloader: DataLoaderConfig = field(default_factory=DataLoaderConfig)

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "DataConfig":
        """Create DataConfig from dictionary."""
        paths = PathsConfig(**config_dict.get("paths", {}))
        split = SplitConfig(**config_dict.get("split", {}))

        # Handle columns config
        columns_dict = config_dict.get("columns", {})
        columns = ColumnsConfig(
            vapor_pressure=columns_dict.get("vapor_pressure", {}),
            critical_temperature=columns_dict.get("critical_temperature", {}),
            critical_pressure=columns_dict.get("critical_pressure", {})
        )

        preprocessing = PreprocessingConfig(**config_dict.get("preprocessing", {}))
        dataloader = DataLoaderConfig(**config_dict.get("dataloader", {}))

        return cls(
            paths=paths,
            split=split,
            columns=columns,
            preprocessing=preprocessing,
            dataloader=dataloader
        )


def load_yaml(path: str) -> Dict[str, Any]:
    """Load YAML file and return as dictionary.

    Args:
        path: Path to YAML file

    Returns:
        Dictionary containing configuration

    Raises:
        FileNotFoundError: If file doesn't exist
        yaml.YAMLError: If file is not valid YAML
    """
    path_obj = Path(path)

    if not path_obj.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with open(path_obj, 'r') as f:
        config = yaml.safe_load(f)

    if config is None:
        config = {}

    return config


def load_model_config(path: str) -> ModelConfig:
    """Load model configuration from YAML file.

    Args:
        path: Path to model config YAML file

    Returns:
        ModelConfig object
    """
    config_dict = load_yaml(path)
    return ModelConfig.from_dict(config_dict)


def load_training_config(path: str) -> TrainingConfig:
    """Load training configuration from YAML file.

    Args:
        path: Path to training config YAML file

    Returns:
        TrainingConfig object
    """
    config_dict = load_yaml(path)
    return TrainingConfig.from_dict(config_dict)


def load_data_config(path: str) -> DataConfig:
    """Load data configuration from YAML file.

    Args:
        path: Path to data config YAML file

    Returns:
        DataConfig object
    """
    config_dict = load_yaml(path)
    return DataConfig.from_dict(config_dict)


def load_all_configs(
    model_config_path: str,
    training_config_path: str,
    data_config_path: str
) -> tuple[ModelConfig, TrainingConfig, DataConfig]:
    """Load all configuration files.

    Args:
        model_config_path: Path to model config YAML
        training_config_path: Path to training config YAML
        data_config_path: Path to data config YAML

    Returns:
        Tuple of (ModelConfig, TrainingConfig, DataConfig)
    """
    model_config = load_model_config(model_config_path)
    training_config = load_training_config(training_config_path)
    data_config = load_data_config(data_config_path)

    return model_config, training_config, data_config
