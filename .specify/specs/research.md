# Research Document: Vapor Pressure GNN Predictor

| Field | Value |
|-------|-------|
| **Feature** | 001-vapor-pressure-predictor |
| **Created** | 2025-12-06 |
| **Last Updated** | 2025-12-06 |

---

## 1. Wagner Equation Deep Dive

### 1.1 Standard Wagner Equation Formulation

The Wagner equation is a widely used correlation for vapor pressure:

```
ln(P_r) = (T_c/T) × [A·τ + B·τ^1.5 + C·τ^3 + D·τ^6]

where:
- P_r = P/P_c (reduced pressure)
- T_c = critical temperature
- P_c = critical pressure
- τ = 1 - T/T_c (reduced temperature complement)
- A, B, C, D = substance-specific parameters
```

**Decision**: The model predicts A, B, C, D, and T_c. The vapor pressure is computed using these parameters and the input temperature.

### 1.3 Numerical Stability Considerations

**Issue 1: τ near 0 (T approaching T_c)**
- As T → T_c, τ → 0, and ln(P) should approach ln(P_c)
- Implementation: Add small epsilon to τ when T is very close to T_c

**Issue 2: T > T_c**
- Physically invalid region (supercritical)
- Implementation: Clamp T to be at most T_c - epsilon during inference

**Issue 3: Gradient flow through τ**
- τ depends on T_c which is a model output
- Must ensure gradients flow correctly for backpropagation

```python
# Recommended implementation
def wagner_equation(T, Tc, A, B, C, D, eps=1e-6):
    tau = 1 - T / (Tc + eps)
    tau = torch.clamp(tau, min=eps)  # Ensure positive τ
    
    term1 = A * tau
    term2 = B * torch.pow(tau, 1.5)
    term3 = C * torch.pow(tau, 3)
    term4 = D * torch.pow(tau, 6)
    
    ln_P = (Tc / T) * (term1 + term2 + term3 + term4)
    return ln_P
```

---

## 2. GNN Architecture Research

### 2.1 GNN Layer Options in PyTorch Geometric

| Layer | Description | Pros | Cons |
|-------|-------------|------|------|
| GCNConv | Graph Convolutional Network | Simple, fast | Limited expressiveness |
| GATConv | Graph Attention Network | Learns edge importance | Higher compute cost |
| GINConv | Graph Isomorphism Network | Maximally expressive | May overfit |
| SAGEConv | GraphSAGE | Good for large graphs | May not capture full structure |
| TransformerConv | Graph Transformer | Very expressive | Highest compute cost |

**Decision**: Start with **GINConv** (Graph Isomorphism Network) as it has been shown to be maximally expressive for molecular property prediction. Provide configuration option to switch to GATConv for comparison.

### 2.2 Pooling Strategy Analysis

| Pooling | Formula | Use Case |
|---------|---------|----------|
| Sum | Σ h_i | Size-sensitive properties |
| Mean | (1/n) Σ h_i | Size-invariant properties |
| Max | max(h_i) | Presence of features |
| Attention | Σ α_i · h_i | Learned importance |

**Decision**: Use **Sum Pooling** as specified in requirements. This is appropriate because:
1. Vapor pressure correlates with molecular size
2. More atoms generally means higher boiling point
3. Preserves information about molecular composition

```python
from torch_geometric.nn import global_add_pool

# Sum pooling implementation
mol_embedding = global_add_pool(node_embeddings, batch)
```

### 2.3 Molecular Featurization

#### Atom Features (Recommended)
| Feature | Encoding | Dimension |
|---------|----------|-----------|
| Atomic number | One-hot (H, C, N, O, Si, F, P, S, Cl, Br, I, other) | 12 |
| Degree | One-hot (0-6) | 7 |
| Formal charge | Integer | 1 |
| Hybridization | One-hot (sp, sp2, sp3, sp3d, sp3d2) | 5 |
| Aromaticity | Binary | 1 |
| Is in ring | Binary | 1 |
| Number of H | One-hot (0-4) | 5 |

**Total atom feature dimension**: ~31

#### Bond Features (Recommended)
| Feature | Encoding | Dimension |
|---------|----------|-----------|
| Bond type | One-hot (single, double, triple, aromatic) | 4 |
| Conjugated | Binary | 1 |
| In ring | Binary | 1 |
| Stereo | One-hot (none, any, Z, E, CIS, TRANS) | 6 |

**Total bond feature dimension**: ~12

---

## 3. Multi-Task Learning Strategy

### 3.1 Loss Function Design

Two tasks with different data availability:
1. **Critical Temperature (T_c)**: Only for molecules in the critical temperature dataset
2. **Vapor Pressure (P)**: For all molecules in the vapor pressure dataset

```python
def multi_task_loss(pred_Tc, true_Tc, pred_P, true_P, 
                    has_Tc, alpha=1.0, beta=1.0):
    # Critical temperature loss (masked)
    if has_Tc.any():
        loss_Tc = F.mse_loss(pred_Tc[has_Tc], true_Tc[has_Tc])
    else:
        loss_Tc = 0.0
    
    # Vapor pressure loss (always available)
    loss_P = F.mse_loss(pred_P, true_P)
    
    return alpha * loss_Tc + beta * loss_P
```

### 3.2 Handling Missing Labels

**Approach 1: Masked Loss**
- Only compute loss for samples with labels
- Simple and commonly used
- **Selected for this project**

**Approach 2: Label Propagation**
- Estimate missing T_c from similar molecules
- Requires molecular similarity computation
- More complex

### 3.3 Loss Weight Balancing

**Options:**
1. **Fixed weights**: α and β are hyperparameters
2. **Uncertainty weighting**: Learn weights based on homoscedastic uncertainty
3. **Gradient normalization**: Balance gradients from both tasks

**Decision**: Start with fixed weights (α=1.0, β=1.0), tune based on validation performance.

---

## 4. PyTorch Geometric Implementation Details

### 4.1 Data Handling

```python
from torch_geometric.data import Data, InMemoryDataset, DataLoader

class VaporPressureData(Data):
    def __init__(self, x, edge_index, edge_attr, temperature, 
                 vapor_pressure, critical_temp=None):
        super().__init__()
        self.x = x                        # Node features [num_nodes, num_features]
        self.edge_index = edge_index      # Edge connectivity [2, num_edges]
        self.edge_attr = edge_attr        # Edge features [num_edges, num_edge_features]
        self.temperature = temperature    # Temperature scalar or tensor
        self.vapor_pressure = vapor_pressure  # Target vapor pressure
        self.critical_temp = critical_temp    # Optional critical temperature
        self.has_tc = critical_temp is not None
```

### 4.2 Batch Handling

PyTorch Geometric automatically handles batching with `DataLoader`:

```python
from torch_geometric.loader import DataLoader

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

for batch in train_loader:
    # batch.x: [total_nodes_in_batch, num_features]
    # batch.edge_index: [2, total_edges_in_batch]
    # batch.batch: [total_nodes_in_batch] - maps node to graph
    # batch.temperature: [batch_size]
    # batch.vapor_pressure: [batch_size]
```

### 4.3 Version Compatibility

| Package | Minimum Version | Notes |
|---------|-----------------|-------|
| PyTorch | 2.0.0 | Required for performance |
| PyTorch Geometric | 2.3.0 | For latest features |
| torch-scatter | 2.1.0 | Dependency |
| torch-sparse | 0.6.15 | Dependency |
| RDKit | 2023.03.1 | For SMILES parsing |

---

## 5. Training Best Practices

### 5.1 Hyperparameter Recommendations

| Hyperparameter | Recommended Range | Default |
|----------------|-------------------|---------|
| Learning rate | 1e-4 to 1e-3 | 5e-4 |
| Batch size | 32-128 | 64 |
| Hidden dimension | 128-512 | 256 |
| Number of GNN layers | 3-6 | 4 |
| Dropout | 0.0-0.3 | 0.1 |
| Weight decay | 1e-5 to 1e-4 | 1e-5 |

### 5.2 Learning Rate Scheduling

```python
# Recommended: ReduceLROnPlateau
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, 
    mode='min', 
    factor=0.5, 
    patience=10,
    min_lr=1e-6
)
```

### 5.3 Early Stopping

```python
class EarlyStopping:
    def __init__(self, patience=20, min_delta=1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float('inf')
    
    def __call__(self, val_loss):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            return False  # Don't stop
        else:
            self.counter += 1
            return self.counter >= self.patience  # Stop if patience exceeded
```

---

## 6. Related Work and References

### 6.1 Key Papers

1. **MoleculeNet** (Wu et al., 2018)
   - Benchmark for molecular property prediction
   - Establishes GNN baselines

2. **Chemprop** (Yang et al., 2019)
   - D-MPNN for molecular property prediction
   - State-of-the-art on many benchmarks

3. **SchNet/DimeNet** (Schütt et al., 2018; Gasteiger et al., 2020)
   - 3D molecular representations
   - Higher accuracy but requires 3D structures

### 6.2 Wagner Equation References

1. Wagner, W. (1973). "New vapour pressure measurements..."
   - Original formulation

2. Poling, B.E., Prausnitz, J.M., O'Connell, J.P. (2001). 
   "The Properties of Gases and Liquids"
   - Comprehensive reference for Wagner equation applications

---

## 7. Risk Analysis

| Risk | Likelihood | Impact | Mitigation |
|------|------------|--------|------------|
| Numerical instability in Wagner equation | Medium | High | Careful epsilon handling, gradient clipping |
| Overfitting on small dataset | High | Medium | Dropout, early stopping, data augmentation |
| T_c predictions outside physical range | Medium | High | Softplus activation for T_c output |
| Memory issues with large batches | Low | Medium | Gradient accumulation |
| Poor generalization to new molecules | Medium | High | Diverse training data, validation on scaffolds |

---

## 8. Implementation Decisions Summary

| Decision | Choice | Rationale |
|----------|--------|-----------|
| GNN Layer | GINConv | Maximally expressive, good for molecular data |
| Pooling | Sum | Captures molecular size information |
| T_c activation | Softplus | Ensures positive output |
| Loss weighting | Fixed (tunable) | Simple, effective starting point |
| Missing labels | Masked loss | Standard approach, easy to implement |
| Optimizer | AdamW | Good default for transformers/GNNs |
