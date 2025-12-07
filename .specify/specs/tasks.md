# Task Breakdown: Vapor Pressure GNN Predictor

| Field | Value |
|-------|-------|
| **Feature** | 001-vapor-pressure-predictor |
| **Created** | 2025-12-06 |
| **Plan** | [plan.md](./plan.md) |

---

## Execution Guidelines

- Tasks marked with `[P]` can be executed in parallel
- Tasks must be completed in order within each phase
- Each task includes file paths for implementation
- Checkpoints validate functionality before proceeding

---

## Phase 0: Project Setup

### T001: Initialize Project Structure
**Files**: Project root
**Description**: Create directory structure and initialize project

```
vapor_pressure_gnn/
├── configs/
├── src/vapor_pressure_gnn/
│   ├── data/
│   ├── models/
│   ├── training/
│   └── utils/
├── scripts/
├── tests/
├── notebooks/
└── data/
```

- [ ] Create all directories
- [ ] Create `__init__.py` files in all Python packages

### T002: Create pyproject.toml
**Files**: `pyproject.toml`
**Description**: Define project metadata and dependencies

```toml
[project]
name = "vapor-pressure-gnn"
version = "0.1.0"
description = "GNN model for vapor pressure prediction using Wagner equation"
requires-python = ">=3.9"
dependencies = [
    "torch>=2.0.0",
    "torch-geometric>=2.3.0",
    "rdkit>=2023.03.1",
    "pandas>=2.0.0",
    "numpy>=1.24.0",
    "pyyaml>=6.0",
    "loguru>=0.7.0",
]

[project.optional-dependencies]
dev = ["pytest>=7.0.0", "pytest-cov>=4.0.0"]
```

- [ ] Create `pyproject.toml` with all dependencies
- [ ] Add development dependencies

### T003: [P] Create Configuration Files
**Files**: `configs/model.yaml`, `configs/training.yaml`, `configs/data.yaml`
**Description**: Create default configuration files

- [ ] Create `configs/model.yaml` with model hyperparameters
- [ ] Create `configs/training.yaml` with training settings
- [ ] Create `configs/data.yaml` with data paths and splits

### T004: Create Configuration Loader
**Files**: `src/vapor_pressure_gnn/utils/config.py`
**Description**: Implement configuration loading utilities

```python
@dataclass
class ModelConfig: ...
@dataclass  
class TrainingConfig: ...
@dataclass
class DataConfig: ...
def load_config(path: str) -> dict: ...
```

- [ ] Define dataclasses for each config type
- [ ] Implement YAML loading with validation

### ✅ Phase 0 Checkpoint
- [ ] Project structure created
- [ ] Dependencies installable with `pip install -e .`
- [ ] Configuration files load correctly

---

## Phase 1: Data Pipeline

### T005: Implement Atom Featurizer
**Files**: `src/vapor_pressure_gnn/data/featurizer.py`
**Description**: Create atom feature extraction

```python
def get_atom_features(atom) -> np.ndarray:
    """Extract 31-dimensional atom feature vector."""
```

- [ ] Implement atomic number encoding (one-hot, 11 dims)
- [ ] Implement degree encoding (one-hot, 7 dims)
- [ ] Implement formal charge (scalar)
- [ ] Implement hybridization encoding (one-hot, 5 dims)
- [ ] Implement aromaticity (binary)
- [ ] Implement ring membership (binary)
- [ ] Implement hydrogen count (one-hot, 5 dims)

### T006: [P] Implement Bond Featurizer
**Files**: `src/vapor_pressure_gnn/data/featurizer.py`
**Description**: Create bond feature extraction

```python
def get_bond_features(bond) -> np.ndarray:
    """Extract 12-dimensional bond feature vector."""
```

- [ ] Implement bond type encoding (one-hot, 4 dims)
- [ ] Implement conjugation (binary)
- [ ] Implement ring membership (binary)
- [ ] Implement stereo encoding (one-hot, 6 dims)

### T007: Implement MolecularFeaturizer Class
**Files**: `src/vapor_pressure_gnn/data/featurizer.py`
**Description**: Complete featurizer class

```python
class MolecularFeaturizer:
    def featurize(self, smiles: str) -> Optional[MolecularGraph]: ...
    def featurize_batch(self, smiles_list: List[str]) -> List[MolecularGraph]: ...
```

- [ ] Implement SMILES to RDKit mol conversion
- [ ] Implement SMILES canonicalization
- [ ] Implement graph construction (edge_index)
- [ ] Handle invalid SMILES gracefully

### T008: Write Featurizer Tests
**Files**: `tests/test_data/test_featurizer.py`
**Description**: Unit tests for featurization

- [ ] Test atom feature dimensions
- [ ] Test bond feature dimensions
- [ ] Test known molecules (ethanol, benzene)
- [ ] Test invalid SMILES handling

### T009: Implement Data Loading Utilities
**Files**: `src/vapor_pressure_gnn/data/utils.py`
**Description**: CSV loading and preprocessing

```python
def load_vapor_pressure_data(path: str) -> pd.DataFrame: ...
def load_critical_temp_data(path: str) -> pd.DataFrame: ...
def merge_datasets(vp_df: pd.DataFrame, tc_df: pd.DataFrame) -> pd.DataFrame: ...
```

- [ ] Implement CSV loading with validation
- [ ] Implement SMILES canonicalization
- [ ] Implement dataset merging on SMILES
- [ ] Add data statistics logging

### T010: Implement VaporPressureDataset
**Files**: `src/vapor_pressure_gnn/data/dataset.py`
**Description**: PyTorch Geometric Dataset class

```python
class VaporPressureDataset(InMemoryDataset):
    def __init__(self, root, vp_file, tc_file=None, ...): ...
    def process(self): ...
    def len(self) -> int: ...
    def get(self, idx) -> Data: ...
```

- [ ] Implement dataset initialization
- [ ] Implement data processing pipeline
- [ ] Implement train/val/test splitting
- [ ] Save processed data to disk

### T011: Implement Custom Data Object
**Files**: `src/vapor_pressure_gnn/data/dataset.py`
**Description**: Extend PyG Data for vapor pressure

```python
class VaporPressureData(Data):
    temperature: torch.Tensor
    vapor_pressure: torch.Tensor
    critical_temp: torch.Tensor
    has_tc: torch.Tensor
```

- [ ] Define custom Data class with required attributes
- [ ] Implement proper batching behavior
- [ ] Add `__inc__` and `__cat_dim__` methods if needed

### T012: Write Dataset Tests
**Files**: `tests/test_data/test_dataset.py`
**Description**: Unit tests for dataset

- [ ] Test dataset creation with sample data
- [ ] Test data loading and preprocessing
- [ ] Test batching behavior
- [ ] Test missing critical temperature handling

### ✅ Phase 1 Checkpoint
- [ ] Featurizer converts SMILES to graphs correctly
- [ ] Dataset loads and processes CSV files
- [ ] DataLoader produces correct batches
- [ ] All Phase 1 tests pass

---

## Phase 2: Model Architecture

### T013: Implement GNN Encoder
**Files**: `src/vapor_pressure_gnn/models/gnn_encoder.py`
**Description**: Graph Neural Network encoder

```python
class GNNEncoder(nn.Module):
    def __init__(self, atom_dim, bond_dim, hidden_dim, num_layers, gnn_type, dropout): ...
    def forward(self, x, edge_index, edge_attr, batch) -> Tensor: ...
```

- [ ] Implement input projection layer
- [ ] Implement GNN layer stack (GIN/GAT/GCN)
- [ ] Implement batch normalization
- [ ] Implement sum pooling for graph representation
- [ ] Add dropout regularization

### T014: [P] Implement GNN Layer Factory
**Files**: `src/vapor_pressure_gnn/models/gnn_encoder.py`
**Description**: Factory for different GNN layers

```python
def get_gnn_layer(gnn_type: str, in_dim: int, out_dim: int) -> nn.Module: ...
```

- [ ] Implement GINConv wrapper
- [ ] Implement GATConv wrapper
- [ ] Implement GCNConv wrapper
- [ ] Add configuration validation

### T015: Implement Wagner Equation Module
**Files**: `src/vapor_pressure_gnn/models/wagner.py`
**Description**: Differentiable Wagner equation

```python
class WagnerEquation(nn.Module):
    def __init__(self, eps: float = 1e-6): ...
    def forward(self, temperature, critical_temp, A, B, C, D) -> Tensor: ...
```

- [ ] Implement Wagner equation formula
- [ ] Add numerical stability (epsilon, clamping)
- [ ] Support batch computation
- [ ] Ensure gradient flow

### T016: Write Wagner Equation Tests
**Files**: `tests/test_models/test_wagner.py`
**Description**: Unit tests for Wagner equation

- [ ] Test known values (water, ethanol)
- [ ] Test edge cases (T near Tc)
- [ ] Test gradient flow (backpropagation)
- [ ] Test batch computation

### T017: Implement Output Heads
**Files**: `src/vapor_pressure_gnn/models/output_heads.py`
**Description**: Prediction heads

```python
class WagnerParameterHead(nn.Module): ...
class CriticalTemperatureHead(nn.Module): ...
```

- [ ] Implement Wagner parameter head (outputs A, B, C, D)
- [ ] Implement critical temperature head (with Softplus)
- [ ] Add MLP layers with activation

### T018: Implement Full Model
**Files**: `src/vapor_pressure_gnn/models/vapor_pressure_model.py`
**Description**: Complete VaporPressureGNN model

```python
class VaporPressureGNN(nn.Module):
    def __init__(self, config: ModelConfig): ...
    def forward(self, x, edge_index, edge_attr, batch, temperature) -> Dict[str, Tensor]: ...
    def predict(self, smiles, temperature) -> Dict[str, np.ndarray]: ...
```

- [ ] Assemble encoder and output heads
- [ ] Implement forward pass
- [ ] Implement convenience predict method
- [ ] Add model summary printing

### T019: Write Model Tests
**Files**: `tests/test_models/test_model.py`
**Description**: Unit tests for full model

- [ ] Test model initialization
- [ ] Test forward pass dimensions
- [ ] Test output ranges (Tc > 0)
- [ ] Test predict method

### ✅ Phase 2 Checkpoint
- [ ] GNN encoder produces correct output dimensions
- [ ] Wagner equation computes correctly
- [ ] Full model forward pass succeeds
- [ ] All Phase 2 tests pass

---

## Phase 3: Training Pipeline

### T020: Implement Loss Functions
**Files**: `src/vapor_pressure_gnn/training/losses.py`
**Description**: Multi-task loss function

```python
class MultiTaskLoss(nn.Module):
    def __init__(self, weight_tc, weight_vp): ...
    def forward(self, pred_tc, true_tc, pred_vp, true_vp, has_tc) -> Dict[str, Tensor]: ...
```

- [ ] Implement MSE loss for critical temperature
- [ ] Implement MSE loss for vapor pressure
- [ ] Implement masked loss for missing labels
- [ ] Return individual and total losses

### T021: [P] Implement Evaluation Metrics
**Files**: `src/vapor_pressure_gnn/training/metrics.py`
**Description**: Evaluation metrics

```python
def compute_metrics(pred, true) -> Dict[str, float]:
    return {'mse': ..., 'mae': ..., 'r2': ...}
```

- [ ] Implement MSE computation
- [ ] Implement MAE computation
- [ ] Implement R² computation
- [ ] Add per-task metric computation

### T022: Implement Trainer Class
**Files**: `src/vapor_pressure_gnn/training/trainer.py`
**Description**: Training loop manager

```python
class Trainer:
    def __init__(self, model, train_loader, val_loader, config): ...
    def train_epoch(self) -> Dict[str, float]: ...
    def validate(self) -> Dict[str, float]: ...
    def train(self) -> Dict[str, List[float]]: ...
```

- [ ] Implement training epoch
- [ ] Implement validation loop
- [ ] Implement learning rate scheduling
- [ ] Implement early stopping
- [ ] Add progress logging

### T023: Implement Checkpointing
**Files**: `src/vapor_pressure_gnn/utils/checkpoint.py`
**Description**: Model checkpoint utilities

```python
def save_checkpoint(model, optimizer, scheduler, epoch, path): ...
def load_checkpoint(path, model, optimizer=None, scheduler=None): ...
```

- [ ] Implement checkpoint saving
- [ ] Implement checkpoint loading
- [ ] Include training metadata
- [ ] Add checkpoint validation

### T024: Write Training Tests
**Files**: `tests/test_training/test_trainer.py`
**Description**: Training pipeline tests

- [ ] Test loss computation
- [ ] Test single training step
- [ ] Test checkpoint save/load
- [ ] Test early stopping

### ✅ Phase 3 Checkpoint
- [ ] Loss function computes correctly
- [ ] Training loop runs without errors
- [ ] Checkpoints save and load correctly
- [ ] All Phase 3 tests pass

---

## Phase 4: Scripts and Interface

### T025: Create Training Script
**Files**: `scripts/train.py`
**Description**: Command-line training script

```bash
python scripts/train.py \
    --config configs/training.yaml \
    --model-config configs/model.yaml \
    --data-config configs/data.yaml \
    --output-dir checkpoints/run_001
```

- [ ] Implement argument parsing
- [ ] Implement configuration loading
- [ ] Implement dataset creation
- [ ] Implement training execution
- [ ] Add logging and progress reporting

### T026: [P] Create Evaluation Script
**Files**: `scripts/evaluate.py`
**Description**: Model evaluation script

```bash
python scripts/evaluate.py \
    --checkpoint checkpoints/best_model.pt \
    --data-config configs/data.yaml \
    --split test
```

- [ ] Implement argument parsing
- [ ] Implement model loading
- [ ] Implement evaluation metrics
- [ ] Generate evaluation report

### T027: [P] Create Prediction Script
**Files**: `scripts/predict.py`
**Description**: Inference script

```bash
python scripts/predict.py \
    --checkpoint checkpoints/best_model.pt \
    --smiles "CCO" \
    --temperature 298.15 313.15 333.15
```

- [ ] Implement argument parsing
- [ ] Implement model loading
- [ ] Implement single/batch prediction
- [ ] Output formatted results

### T028: Create Python API
**Files**: `src/vapor_pressure_gnn/__init__.py`
**Description**: Public API exports

```python
from vapor_pressure_gnn import (
    VaporPressureGNN,
    load_model,
    VaporPressureDataset,
    MolecularFeaturizer
)
```

- [ ] Export main classes
- [ ] Implement `load_model` helper function
- [ ] Add version information

### ✅ Phase 4 Checkpoint
- [ ] Training script runs end-to-end
- [ ] Evaluation script produces metrics
- [ ] Prediction script outputs results
- [ ] Python API is importable

---

## Phase 5: Testing and Documentation

### T029: Create Sample Data
**Files**: `tests/test_data/fixtures/`
**Description**: Test fixtures

- [ ] Create sample `vapor_pressure.csv` (10-20 molecules)
- [ ] Create sample `critical_temperature.csv` (10-20 molecules)
- [ ] Document fixture data sources

### T030: [P] Write Integration Tests
**Files**: `tests/test_integration.py`
**Description**: End-to-end tests

- [ ] Test full training pipeline on sample data
- [ ] Test model save/load cycle
- [ ] Test inference on trained model

### T031: [P] Create Example Notebook
**Files**: `notebooks/example_usage.ipynb`
**Description**: Usage examples

- [ ] Data loading and exploration
- [ ] Model training example
- [ ] Inference examples
- [ ] Visualization of predictions

### T032: Write README
**Files**: `README.md`
**Description**: Project documentation

- [ ] Project description and motivation
- [ ] Installation instructions
- [ ] Quick start guide
- [ ] API documentation
- [ ] Citation information

### T033: Write API Documentation
**Files**: `docs/api.md`
**Description**: Detailed API docs

- [ ] Document all public classes
- [ ] Document all public functions
- [ ] Provide usage examples
- [ ] Document configuration options

### ✅ Phase 5 Checkpoint
- [ ] All tests pass (`pytest tests/`)
- [ ] Example notebook runs successfully
- [ ] README is complete
- [ ] Code coverage > 80%

---

## Final Checklist

### Code Quality
- [ ] All functions have docstrings
- [ ] Type hints throughout
- [ ] PEP 8 compliant
- [ ] No circular imports

### Testing
- [ ] Unit tests for all components
- [ ] Integration tests pass
- [ ] Edge cases covered

### Documentation
- [ ] README complete
- [ ] API documented
- [ ] Examples provided
- [ ] Installation tested

### Model Quality
- [ ] Training converges
- [ ] Validation metrics acceptable
- [ ] Predictions physically reasonable

---

## Task Dependencies Graph

```
T001 ──► T002 ──► T003 ──► T004
                    │
                    ▼
T005 ──► T007 ──► T008
  │
T006 ─┘
                    │
                    ▼
T009 ──► T010 ──► T011 ──► T012
                    │
                    ▼
T013 ──► T015 ──► T016
  │
T014 ─┘
                    │
                    ▼
T017 ──► T018 ──► T019
                    │
                    ▼
T020 ──► T022 ──► T023 ──► T024
  │
T021 ─┘
                    │
                    ▼
T025 ──► T028
  │
T026 ─┤
T027 ─┘
                    │
                    ▼
T029 ──► T030 ──► T032 ──► T033
          │
T031 ────┘
```
