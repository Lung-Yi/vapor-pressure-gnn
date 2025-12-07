# Implementation Plan: Vapor Pressure GNN Predictor

| Field | Value |
|-------|-------|
| **Branch** | 001-vapor-pressure-predictor |
| **Date** | 2025-12-06 |
| **Spec** | [spec.md](./spec.md) |
| **Status** | Ready for Implementation |

---

## 1. Technical Context

### 1.1 Technology Stack

| Component | Technology | Version | Notes |
|-----------|------------|---------|-------|
| Language | Python | >= 3.9 | Type hints required |
| Deep Learning | PyTorch | >= 2.0 | CUDA support |
| Graph Neural Networks | PyTorch Geometric | >= 2.3 | Core framework |
| Molecular Processing | RDKit | >= 2023.03 | SMILES parsing |
| Data Handling | Pandas | >= 2.0 | CSV processing |
| Numerical | NumPy | >= 1.24 | Array operations |
| Configuration | PyYAML | >= 6.0 | Config files |
| Logging | loguru | >= 0.7 | Better logging |
| Testing | pytest | >= 7.0 | Unit tests |

### 1.2 Architecture Overview

```
vapor_pressure_gnn/
├── configs/                  # Configuration files
│   ├── model.yaml
│   ├── training.yaml
│   └── data.yaml
├── src/
│   ├── vapor_pressure_gnn/   # Main package
│   │   ├── __init__.py
│   │   ├── data/             # Data loading and processing
│   │   │   ├── __init__.py
│   │   │   ├── dataset.py    # PyG Dataset class
│   │   │   ├── featurizer.py # Molecular featurization
│   │   │   └── utils.py      # Data utilities
│   │   ├── models/           # Model definitions
│   │   │   ├── __init__.py
│   │   │   ├── gnn_encoder.py    # GNN encoder
│   │   │   ├── output_heads.py   # Wagner + Tc heads
│   │   │   ├── wagner.py         # Wagner equation
│   │   │   └── vapor_pressure_model.py  # Full model
│   │   ├── training/         # Training utilities
│   │   │   ├── __init__.py
│   │   │   ├── trainer.py    # Training loop
│   │   │   ├── losses.py     # Loss functions
│   │   │   └── metrics.py    # Evaluation metrics
│   │   └── utils/            # General utilities
│   │       ├── __init__.py
│   │       ├── config.py     # Configuration handling
│   │       └── checkpoint.py # Model checkpointing
├── scripts/
│   ├── train.py              # Training script
│   ├── evaluate.py           # Evaluation script
│   └── predict.py            # Inference script
├── tests/
│   ├── test_data/
│   ├── test_models/
│   └── test_training/
├── notebooks/
│   └── example_usage.ipynb
├── data/                     # Data directory (gitignored)
├── checkpoints/              # Model checkpoints (gitignored)
├── pyproject.toml
└── README.md
```

### 1.3 Key Design Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Package Manager | uv/pip | Modern, fast |
| Config Format | YAML | Human readable |
| GNN Layer | GINConv (configurable) | Best for molecules |
| Pooling | Sum | Captures size information |
| Tc Activation | Softplus + offset | Ensures positive |
| Loss Handling | Masked MSE | Handles missing Tc |

---

## 2. Implementation Phases

### Phase 0: Project Setup
- Initialize project structure
- Set up dependency management
- Configure development environment

### Phase 1: Data Pipeline
- Implement SMILES featurization
- Create PyG Dataset class
- Build DataLoader with batching

### Phase 2: Model Architecture
- Implement GNN encoder
- Implement Wagner equation module
- Create output heads
- Assemble full model

### Phase 3: Training Pipeline
- Implement loss functions
- Create training loop
- Add checkpointing and logging
- Implement evaluation metrics

### Phase 4: Inference and Scripts
- Create prediction interface
- Write training script
- Write evaluation script
- Add example notebooks

### Phase 5: Testing and Documentation
- Write unit tests
- Write integration tests
- Complete documentation
- Create usage examples

---

## 3. Detailed Component Specifications

### 3.1 Data Pipeline Components

#### 3.1.1 Molecular Featurizer (`featurizer.py`)

```python
class MolecularFeaturizer:
    """Convert SMILES to graph features."""
    
    ATOM_FEATURES = [
        'atomic_num', 'degree', 'formal_charge', 
        'hybridization', 'is_aromatic', 'is_in_ring', 'num_hs'
    ]
    
    BOND_FEATURES = [
        'bond_type', 'is_conjugated', 'is_in_ring', 'stereo'
    ]
    
    def __init__(self):
        self.atom_dim = 31
        self.bond_dim = 12
    
    def featurize(self, smiles: str) -> MolecularGraph:
        """Convert SMILES to graph representation."""
        ...
    
    def _get_atom_features(self, atom) -> np.ndarray:
        """Extract features for a single atom."""
        ...
    
    def _get_bond_features(self, bond) -> np.ndarray:
        """Extract features for a single bond."""
        ...
```

#### 3.1.2 Dataset Class (`dataset.py`)

```python
class VaporPressureDataset(InMemoryDataset):
    """PyTorch Geometric dataset for vapor pressure prediction."""
    
    def __init__(
        self,
        root: str,
        vp_file: str,
        tc_file: Optional[str] = None,
        transform=None,
        pre_transform=None
    ):
        ...
    
    def process(self):
        """Process raw data into graphs."""
        ...
    
    @property
    def processed_file_names(self) -> List[str]:
        return ['data.pt']
```

### 3.2 Model Components

#### 3.2.1 GNN Encoder (`gnn_encoder.py`)

```python
class GNNEncoder(nn.Module):
    """Graph Neural Network encoder for molecular graphs."""
    
    def __init__(
        self,
        atom_dim: int = 31,
        bond_dim: int = 12,
        hidden_dim: int = 256,
        num_layers: int = 4,
        gnn_type: str = 'gin',
        dropout: float = 0.1
    ):
        ...
    
    def forward(
        self, 
        x: Tensor, 
        edge_index: Tensor, 
        edge_attr: Tensor,
        batch: Tensor
    ) -> Tensor:
        """
        Forward pass through GNN layers.
        
        Returns:
            mol_embedding: [batch_size, hidden_dim]
        """
        ...
```

#### 3.2.2 Wagner Equation Module (`wagner.py`)

```python
class WagnerEquation(nn.Module):
    """Differentiable Wagner equation for vapor pressure."""
    
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
    
    def forward(
        self,
        temperature: Tensor,      # [B] or [B, T]
        critical_temp: Tensor,    # [B]
        A: Tensor,                # [B]
        B: Tensor,                # [B]
        C: Tensor,                # [B]
        D: Tensor                 # [B]
    ) -> Tensor:
        """
        Compute ln(vapor pressure) using Wagner equation.
        
        Returns:
            ln_P: [B] or [B, T]
        """
        tau = 1 - temperature / (critical_temp.unsqueeze(-1) + self.eps)
        tau = torch.clamp(tau, min=self.eps)
        
        term1 = A.unsqueeze(-1) * tau
        term2 = B.unsqueeze(-1) * torch.pow(tau, 1.5)
        term3 = C.unsqueeze(-1) * torch.pow(tau, 3)
        term4 = D.unsqueeze(-1) * torch.pow(tau, 6)
        
        ln_P = (critical_temp.unsqueeze(-1) / temperature) * (
            term1 + term2 + term3 + term4
        )
        
        return ln_P.squeeze(-1)
```

#### 3.2.3 Output Heads (`output_heads.py`)

```python
class WagnerParameterHead(nn.Module):
    """Predict Wagner equation parameters A, B, C, D."""
    
    def __init__(self, input_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 4)  # A, B, C, D
        )
    
    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        params = self.mlp(x)
        return params[:, 0], params[:, 1], params[:, 2], params[:, 3]


class CriticalTemperatureHead(nn.Module):
    """Predict critical temperature (always positive)."""
    
    def __init__(self, input_dim: int, hidden_dim: int = 128, tc_min: float = 100.0):
        super().__init__()
        self.tc_min = tc_min
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, x: Tensor) -> Tensor:
        raw = self.mlp(x).squeeze(-1)
        return F.softplus(raw) + self.tc_min
```

#### 3.2.4 Full Model (`vapor_pressure_model.py`)

```python
class VaporPressureGNN(nn.Module):
    """Complete model for vapor pressure prediction."""
    
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.encoder = GNNEncoder(...)
        self.wagner_head = WagnerParameterHead(...)
        self.tc_head = CriticalTemperatureHead(...)
        self.wagner_eq = WagnerEquation(...)
    
    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Tensor,
        batch: Tensor,
        temperature: Tensor
    ) -> Dict[str, Tensor]:
        # Encode molecular graph
        mol_embed = self.encoder(x, edge_index, edge_attr, batch)
        
        # Predict parameters
        A, B, C, D = self.wagner_head(mol_embed)
        Tc = self.tc_head(mol_embed)
        
        # Compute vapor pressure
        ln_P = self.wagner_eq(temperature, Tc, A, B, C, D)
        
        return {
            'vapor_pressure': ln_P,
            'critical_temp': Tc,
            'wagner_A': A,
            'wagner_B': B,
            'wagner_C': C,
            'wagner_D': D,
            'embedding': mol_embed
        }
    
    def predict(
        self,
        smiles: Union[str, List[str]],
        temperature: Union[float, np.ndarray]
    ) -> Dict[str, np.ndarray]:
        """Convenience method for inference."""
        ...
```

### 3.3 Training Components

#### 3.3.1 Loss Functions (`losses.py`)

```python
class MultiTaskLoss(nn.Module):
    """Combined loss for critical temperature and vapor pressure."""
    
    def __init__(
        self,
        weight_tc: float = 1.0,
        weight_vp: float = 1.0
    ):
        super().__init__()
        self.weight_tc = weight_tc
        self.weight_vp = weight_vp
    
    def forward(
        self,
        pred_tc: Tensor,
        true_tc: Tensor,
        pred_vp: Tensor,
        true_vp: Tensor,
        has_tc: Tensor
    ) -> Dict[str, Tensor]:
        # Critical temperature loss (masked)
        if has_tc.any():
            loss_tc = F.mse_loss(pred_tc[has_tc], true_tc[has_tc])
        else:
            loss_tc = torch.tensor(0.0, device=pred_tc.device)
        
        # Vapor pressure loss
        loss_vp = F.mse_loss(pred_vp, true_vp)
        
        # Combined loss
        total_loss = self.weight_tc * loss_tc + self.weight_vp * loss_vp
        
        return {
            'total': total_loss,
            'tc': loss_tc,
            'vp': loss_vp
        }
```

#### 3.3.2 Trainer (`trainer.py`)

```python
class Trainer:
    """Training loop manager."""
    
    def __init__(
        self,
        model: VaporPressureGNN,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: TrainingConfig
    ):
        ...
    
    def train_epoch(self) -> Dict[str, float]:
        """Run one training epoch."""
        ...
    
    def validate(self) -> Dict[str, float]:
        """Run validation."""
        ...
    
    def train(self) -> Dict[str, List[float]]:
        """Full training loop with early stopping."""
        ...
    
    def save_checkpoint(self, path: str):
        """Save model checkpoint."""
        ...
    
    def load_checkpoint(self, path: str):
        """Load model checkpoint."""
        ...
```

---

## 4. API Contracts

### 4.1 Training Script Interface

```bash
python scripts/train.py \
    --config configs/training.yaml \
    --data-config configs/data.yaml \
    --model-config configs/model.yaml \
    --output-dir checkpoints/run_001
```

### 4.2 Inference Script Interface

```bash
python scripts/predict.py \
    --checkpoint checkpoints/best_model.pt \
    --smiles "CCO" \
    --temperature 298.15 350.0 400.0
```

### 4.3 Python API

```python
from vapor_pressure_gnn import VaporPressureGNN, load_model

# Load trained model
model = load_model('checkpoints/best_model.pt')

# Single prediction
result = model.predict(smiles='CCO', temperature=298.15)
print(f"ln(P) = {result['vapor_pressure']}")
print(f"Tc = {result['critical_temp']}")

# Batch prediction with multiple temperatures
results = model.predict(
    smiles=['CCO', 'CCCO', 'CCCCO'],
    temperature=[298.15, 313.15, 333.15]
)
```

---

## 5. Testing Strategy

### 5.1 Unit Tests

| Component | Test Focus |
|-----------|------------|
| `featurizer.py` | SMILES parsing, feature dimensions |
| `wagner.py` | Numerical stability, edge cases |
| `dataset.py` | Data loading, batching |
| `losses.py` | Loss computation, masking |

### 5.2 Integration Tests

| Test | Description |
|------|-------------|
| `test_end_to_end.py` | Full training pipeline on small dataset |
| `test_inference.py` | Model loading and prediction |
| `test_checkpointing.py` | Save/load model state |

### 5.3 Validation Tests

| Test | Description |
|------|-------------|
| `test_physical_constraints.py` | Tc > 0, reasonable Wagner params |
| `test_gradient_flow.py` | Gradients through Wagner equation |

---

## 6. Progress Tracking

| Phase | Status | Notes |
|-------|--------|-------|
| Phase 0: Project Setup | ⬜ Pending | |
| Phase 1: Data Pipeline | ⬜ Pending | |
| Phase 2: Model Architecture | ⬜ Pending | |
| Phase 3: Training Pipeline | ⬜ Pending | |
| Phase 4: Inference & Scripts | ⬜ Pending | |
| Phase 5: Testing & Docs | ⬜ Pending | |

---

## 7. Dependencies Installation

```bash
# Create environment
uv venv .venv
source .venv/bin/activate

# Install dependencies
uv pip install torch torchvision torchaudio
uv pip install torch-geometric
uv pip install torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-2.0.0+cu118.html
uv pip install rdkit pandas numpy pyyaml loguru
uv pip install pytest pytest-cov

# Install package in development mode
uv pip install -e .
```

---

## 8. Risk Mitigation

| Risk | Mitigation |
|------|------------|
| PyG installation issues | Provide detailed installation guide, Docker option |
| Numerical instability | Extensive testing of Wagner equation edge cases |
| Memory issues | Gradient accumulation, smaller batch sizes |
| Overfitting | Dropout, early stopping, regularization |
