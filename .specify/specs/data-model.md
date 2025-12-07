# Data Model: Vapor Pressure GNN Predictor

| Field | Value |
|-------|-------|
| **Feature** | 001-vapor-pressure-predictor |
| **Created** | 2025-12-06 |

---

## 1. Input Data Schemas

### 1.1 Vapor Pressure Dataset Schema

**File**: `vapor_pressure.csv`

```
smiles,temperature,vapor_pressure
CCO,298.15,-2.345
CCO,313.15,-1.876
CCCO,298.15,-3.456
...
```

| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| `smiles` | string | Valid SMILES, not null | Molecular structure in SMILES notation |
| `temperature` | float | > 0, < critical_temp | Temperature in Kelvin |
| `vapor_pressure` | float | any real value | Natural logarithm of vapor pressure ln(P) |

**Relationships:**
- One SMILES can have multiple rows with different temperatures
- Each row represents one vapor pressure measurement

### 1.2 Critical Temperature Dataset Schema

**File**: `critical_temperature.csv`

```
smiles,critical_temperature
CCO,513.9
CCCO,536.8
...
```

| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| `smiles` | string | Valid SMILES, not null, unique | Molecular structure in SMILES notation |
| `critical_temperature` | float | > 0 | Critical temperature in Kelvin |

**Relationships:**
- One-to-one: Each SMILES has exactly one critical temperature
- May be joined with vapor pressure dataset on SMILES

---

## 2. Internal Data Structures

### 2.1 Molecular Graph Representation

```python
@dataclass
class MolecularGraph:
    """PyTorch Geometric compatible graph representation."""
    
    x: torch.Tensor              # [num_atoms, atom_feature_dim]
    edge_index: torch.Tensor     # [2, num_bonds * 2]  # Undirected
    edge_attr: torch.Tensor      # [num_bonds * 2, bond_feature_dim]
    
    @property
    def num_nodes(self) -> int:
        return self.x.size(0)
    
    @property
    def num_edges(self) -> int:
        return self.edge_index.size(1)
```

### 2.2 Atom Feature Vector

**Dimension**: 31

| Index | Feature | Values | Encoding |
|-------|---------|--------|----------|
| 0-10 | Atomic number | H, C, N, O, Si, F, P, S, Cl, Br, I, Other | One-hot (12) |
| 11-17 | Degree | 0-6 | One-hot (7) |
| 18 | Formal charge | Integer | Scalar |
| 19-23 | Hybridization | sp, sp2, sp3, sp3d, sp3d2 | One-hot (5) |
| 24 | Aromaticity | True/False | Binary |
| 25 | Is in ring | True/False | Binary |
| 26-30 | Number of H | 0-4 | One-hot (5) |

### 2.3 Bond Feature Vector

**Dimension**: 12

| Index | Feature | Values | Encoding |
|-------|---------|--------|----------|
| 0-3 | Bond type | Single, Double, Triple, Aromatic | One-hot (4) |
| 4 | Conjugated | True/False | Binary |
| 5 | In ring | True/False | Binary |
| 6-11 | Stereo | None, Any, Z, E, Cis, Trans | One-hot (6) |

### 2.4 Training Sample Structure

```python
@dataclass
class VaporPressureSample:
    """Single training sample for the model."""
    
    # Graph data
    graph: MolecularGraph
    
    # Target variables
    temperature: float           # Temperature in Kelvin
    vapor_pressure: float        # ln(P) target
    
    # Optional
    critical_temperature: Optional[float] = None  # T_c if available
    smiles: Optional[str] = None                  # Original SMILES
    
    @property
    def has_tc(self) -> bool:
        return self.critical_temperature is not None
```

### 2.5 Batch Structure

```python
@dataclass
class VaporPressureBatch:
    """Batched data for model forward pass."""
    
    # Graph data (concatenated)
    x: torch.Tensor              # [total_atoms, atom_dim]
    edge_index: torch.Tensor     # [2, total_bonds]
    edge_attr: torch.Tensor      # [total_bonds, bond_dim]
    batch: torch.Tensor          # [total_atoms] - graph membership
    
    # Targets (per graph)
    temperature: torch.Tensor    # [batch_size]
    vapor_pressure: torch.Tensor # [batch_size]
    
    # Optional targets
    critical_temperature: torch.Tensor  # [batch_size], -1 for missing
    has_tc: torch.Tensor               # [batch_size], boolean mask
```

---

## 3. Model Output Structure

### 3.1 Raw Model Output

```python
@dataclass
class ModelOutput:
    """Raw output from the GNN model."""
    
    # Wagner equation parameters (per molecule)
    wagner_A: torch.Tensor       # [batch_size]
    wagner_B: torch.Tensor       # [batch_size]
    wagner_C: torch.Tensor       # [batch_size]
    wagner_D: torch.Tensor       # [batch_size]
    
    # Critical temperature prediction
    critical_temp: torch.Tensor  # [batch_size], always positive
    
    # Molecular embedding (intermediate)
    mol_embedding: torch.Tensor  # [batch_size, hidden_dim]
```

### 3.2 Prediction Output

```python
@dataclass
class PredictionOutput:
    """Final prediction output including computed vapor pressure."""
    
    # Predicted vapor pressure
    vapor_pressure: torch.Tensor      # [batch_size] or [batch_size, num_temps]
    
    # Wagner parameters
    wagner_params: Dict[str, torch.Tensor]  # A, B, C, D
    
    # Critical temperature
    critical_temp: torch.Tensor       # [batch_size]
    
    # Input reference
    temperature: torch.Tensor         # [batch_size] or [batch_size, num_temps]
```

---

## 4. Configuration Schema

### 4.1 Model Configuration

```yaml
# config/model.yaml
model:
  # GNN encoder
  atom_feature_dim: 31
  bond_feature_dim: 12
  hidden_dim: 256
  num_layers: 4
  gnn_type: "gin"  # Options: gin, gat, gcn, sage
  
  # Pooling
  pooling: "sum"  # Options: sum, mean, attention
  
  # Output heads
  wagner_head_dim: 128
  tc_head_dim: 128
  
  # Regularization
  dropout: 0.1
  
  # Numerical stability
  tc_min: 100.0    # Minimum T_c in Kelvin
  wagner_eps: 1e-6
```

### 4.2 Training Configuration

```yaml
# config/training.yaml
training:
  # Optimization
  optimizer: "adamw"
  learning_rate: 0.0005
  weight_decay: 0.00001
  batch_size: 64
  max_epochs: 500
  
  # Learning rate schedule
  scheduler: "reduce_on_plateau"
  scheduler_patience: 10
  scheduler_factor: 0.5
  min_lr: 0.000001
  
  # Early stopping
  early_stopping_patience: 20
  
  # Loss weights
  loss_weight_tc: 1.0
  loss_weight_vp: 1.0
  
  # Checkpointing
  checkpoint_dir: "checkpoints"
  save_every_n_epochs: 10
  
  # Reproducibility
  seed: 42
```

### 4.3 Data Configuration

```yaml
# config/data.yaml
data:
  # File paths
  vapor_pressure_file: "data/vapor_pressure.csv"
  critical_temp_file: "data/critical_temperature.csv"
  
  # Splitting
  train_ratio: 0.8
  val_ratio: 0.1
  test_ratio: 0.1
  split_seed: 42
  
  # Preprocessing
  canonicalize_smiles: true
  filter_invalid: true
  
  # Normalization
  normalize_temperature: false
  normalize_vapor_pressure: false  # Already in log scale
```

---

## 5. Checkpoint Schema

### 5.1 Model Checkpoint

```python
checkpoint = {
    # Model state
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "scheduler_state_dict": scheduler.state_dict(),
    
    # Training progress
    "epoch": current_epoch,
    "best_val_loss": best_val_loss,
    "train_losses": train_loss_history,
    "val_losses": val_loss_history,
    
    # Configuration
    "model_config": model_config,
    "training_config": training_config,
    
    # Metadata
    "timestamp": datetime.now().isoformat(),
    "pytorch_version": torch.__version__,
    "pyg_version": torch_geometric.__version__,
}
```

### 5.2 Inference-Only Checkpoint

```python
inference_checkpoint = {
    "model_state_dict": model.state_dict(),
    "model_config": model_config,
    "atom_featurizer_config": atom_config,
    "bond_featurizer_config": bond_config,
}
```

---

## 6. Entity Relationship Diagram

```
┌─────────────────────┐
│ VaporPressureData   │
├─────────────────────┤
│ smiles (PK, FK)     │──┐
│ temperature (PK)    │  │
│ vapor_pressure      │  │
└─────────────────────┘  │
                         │
┌─────────────────────┐  │
│ CriticalTempData    │  │
├─────────────────────┤  │
│ smiles (PK)         │──┘
│ critical_temperature│
└─────────────────────┘

         ↓ Joins on SMILES
         
┌─────────────────────────────┐
│ TrainingSample              │
├─────────────────────────────┤
│ graph: MolecularGraph       │
│ temperature: float          │
│ vapor_pressure: float       │
│ critical_temperature?: float│
└─────────────────────────────┘

         ↓ Batching
         
┌─────────────────────────────┐
│ Batch                       │
├─────────────────────────────┤
│ batched_graphs              │
│ temperatures [B]            │
│ vapor_pressures [B]         │
│ critical_temps [B]          │
│ has_tc_mask [B]             │
└─────────────────────────────┘
```

---

## 7. Data Flow Diagram

```
                    Input CSVs
                        │
                        ▼
┌─────────────────────────────────────────────────┐
│               Data Loading                       │
│  ┌──────────────┐    ┌──────────────────────┐  │
│  │ VP CSV       │    │ Critical Temp CSV    │  │
│  │ (smiles,T,P) │    │ (smiles, Tc)         │  │
│  └──────┬───────┘    └──────────┬───────────┘  │
│         │                       │              │
│         └───────────┬───────────┘              │
│                     ▼                          │
│            Join on SMILES                      │
└─────────────────────┬───────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────┐
│            Featurization                         │
│  ┌──────────────────────────────────────────┐  │
│  │  SMILES → RDKit Mol → Graph              │  │
│  │  • Atom features [N, 31]                 │  │
│  │  • Bond features [E, 12]                 │  │
│  │  • Edge index [2, E]                     │  │
│  └──────────────────────────────────────────┘  │
└─────────────────────┬───────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────┐
│              DataLoader                          │
│  ┌──────────────────────────────────────────┐  │
│  │  Batch creation                           │  │
│  │  • Graph collation                        │  │
│  │  • Target stacking                        │  │
│  │  • Mask generation                        │  │
│  └──────────────────────────────────────────┘  │
└─────────────────────┬───────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────┐
│               Model                              │
│  ┌──────────────────────────────────────────┐  │
│  │  GNN Encoder → Sum Pooling → Output      │  │
│  │  Output: A, B, C, D, Tc                  │  │
│  └──────────────────────────────────────────┘  │
└─────────────────────┬───────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────┐
│           Wagner Equation                        │
│  ┌──────────────────────────────────────────┐  │
│  │  ln(P) = f(T, Tc, A, B, C, D)            │  │
│  └──────────────────────────────────────────┘  │
└─────────────────────┬───────────────────────────┘
                      │
                      ▼
                  Predictions
                  (ln(P), Tc)
```

---

## 8. Validation Rules

### 8.1 Input Validation

| Field | Rule | Error Message |
|-------|------|---------------|
| smiles | Must be valid SMILES | "Invalid SMILES: {smiles}" |
| smiles | Must convert to RDKit mol | "Could not parse SMILES: {smiles}" |
| temperature | Must be > 0 | "Temperature must be positive" |
| temperature | Should be < 1000 K | "Warning: unusually high temperature" |
| vapor_pressure | Must be finite | "Vapor pressure must be finite" |
| critical_temperature | Must be > 0 | "Critical temperature must be positive" |

### 8.2 Output Validation

| Field | Rule | Action |
|-------|------|--------|
| critical_temp | Must be > tc_min | Apply Softplus + tc_min |
| vapor_pressure | Should be finite | Clamp to [-50, 50] |
| wagner_params | Should be in reasonable range | Log warning if |param| > 100 |
