# Quickstart Guide: Vapor Pressure GNN Predictor

| Field | Value |
|-------|-------|
| **Feature** | 001-vapor-pressure-predictor |
| **Purpose** | Validate key functionality |

---

## 1. Installation Verification

### 1.1 Environment Setup

```bash
# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# or
.venv\Scripts\activate     # Windows

# Install dependencies
pip install -e .
```

### 1.2 Verify Imports

```python
# test_imports.py
import torch
import torch_geometric
import rdkit
import pandas as pd

print(f"PyTorch: {torch.__version__}")
print(f"PyTorch Geometric: {torch_geometric.__version__}")
print(f"RDKit: {rdkit.__version__}")

# Verify CUDA (if available)
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA version: {torch.version.cuda}")
```

**Expected**: All imports succeed, versions printed.

---

## 2. Core Functionality Tests

### 2.1 Molecular Featurization

```python
from vapor_pressure_gnn.data import MolecularFeaturizer

featurizer = MolecularFeaturizer()

# Test with ethanol
smiles = "CCO"
graph = featurizer.featurize(smiles)

print(f"SMILES: {smiles}")
print(f"Atoms (nodes): {graph.num_nodes}")
print(f"Bonds (edges): {graph.num_edges // 2}")  # Undirected
print(f"Atom feature dim: {graph.x.shape[1]}")
print(f"Bond feature dim: {graph.edge_attr.shape[1]}")
```

**Expected**:
- Ethanol (CCO): 3 atoms, 2 bonds
- Atom feature dim: 31
- Bond feature dim: 12

### 2.2 Dataset Creation

```python
from vapor_pressure_gnn.data import VaporPressureDataset
from torch_geometric.loader import DataLoader

# Create dataset from sample data
dataset = VaporPressureDataset(
    root='./data/processed',
    vp_file='./data/vapor_pressure.csv',
    tc_file='./data/critical_temperature.csv'
)

print(f"Dataset size: {len(dataset)}")
print(f"First sample: {dataset[0]}")

# Create DataLoader
loader = DataLoader(dataset, batch_size=4, shuffle=True)
batch = next(iter(loader))

print(f"Batch x shape: {batch.x.shape}")
print(f"Batch edge_index shape: {batch.edge_index.shape}")
print(f"Batch temperature shape: {batch.temperature.shape}")
```

**Expected**: Dataset loads, batching works correctly.

### 2.3 Model Forward Pass

```python
from vapor_pressure_gnn import VaporPressureGNN
from vapor_pressure_gnn.utils import load_config

# Load model configuration
config = load_config('configs/model.yaml')

# Create model
model = VaporPressureGNN(config)
print(model)

# Forward pass
batch = next(iter(loader))
output = model(
    x=batch.x,
    edge_index=batch.edge_index,
    edge_attr=batch.edge_attr,
    batch=batch.batch,
    temperature=batch.temperature
)

print(f"Predicted vapor pressure shape: {output['vapor_pressure'].shape}")
print(f"Predicted Tc shape: {output['critical_temp'].shape}")
print(f"Predicted Tc values: {output['critical_temp']}")
```

**Expected**:
- Output shapes match batch size
- Tc values are positive (> 100 K)

### 2.4 Wagner Equation Verification

```python
from vapor_pressure_gnn.models import WagnerEquation
import torch

wagner = WagnerEquation()

# Test with known parameters (example)
T = torch.tensor([298.15, 313.15, 333.15])  # Temperatures
Tc = torch.tensor([513.9])  # Critical temp of ethanol
A = torch.tensor([-8.51838])
B = torch.tensor([0.34163])
C = torch.tensor([-5.73683])
D = torch.tensor([8.32581])

ln_P = wagner(T, Tc.expand_as(T), A.expand_as(T), B.expand_as(T), 
              C.expand_as(T), D.expand_as(T))

print(f"Temperatures: {T}")
print(f"Predicted ln(P): {ln_P}")
```

**Expected**: ln(P) values are reasonable (typically between -10 and 10).

---

## 3. Training Verification

### 3.1 Single Training Step

```python
from vapor_pressure_gnn import VaporPressureGNN
from vapor_pressure_gnn.training import MultiTaskLoss
import torch.optim as optim

# Setup
model = VaporPressureGNN(config)
criterion = MultiTaskLoss(weight_tc=1.0, weight_vp=1.0)
optimizer = optim.AdamW(model.parameters(), lr=5e-4)

# Get batch
batch = next(iter(loader))

# Forward pass
model.train()
output = model(
    x=batch.x,
    edge_index=batch.edge_index,
    edge_attr=batch.edge_attr,
    batch=batch.batch,
    temperature=batch.temperature
)

# Compute loss
losses = criterion(
    pred_tc=output['critical_temp'],
    true_tc=batch.critical_temp,
    pred_vp=output['vapor_pressure'],
    true_vp=batch.vapor_pressure,
    has_tc=batch.has_tc
)

print(f"Total loss: {losses['total'].item():.4f}")
print(f"Tc loss: {losses['tc'].item():.4f}")
print(f"VP loss: {losses['vp'].item():.4f}")

# Backward pass
optimizer.zero_grad()
losses['total'].backward()
optimizer.step()

print("Training step successful!")
```

**Expected**: Loss computes and backward pass succeeds.

### 3.2 Mini Training Loop

```python
from vapor_pressure_gnn.training import Trainer

# Create trainer
trainer = Trainer(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    config=training_config
)

# Train for a few epochs
history = trainer.train(max_epochs=5)

print(f"Training losses: {history['train_loss']}")
print(f"Validation losses: {history['val_loss']}")
```

**Expected**: Loss decreases over epochs.

---

## 4. Inference Verification

### 4.1 Load Trained Model

```python
from vapor_pressure_gnn import load_model

# Load from checkpoint
model = load_model('checkpoints/best_model.pt')
model.eval()
```

### 4.2 Single Molecule Prediction

```python
result = model.predict(smiles='CCO', temperature=298.15)

print(f"Molecule: Ethanol (CCO)")
print(f"Temperature: 298.15 K")
print(f"Predicted ln(P): {result['vapor_pressure']:.4f}")
print(f"Predicted Tc: {result['critical_temp']:.2f} K")
print(f"Wagner A: {result['wagner_A']:.4f}")
print(f"Wagner B: {result['wagner_B']:.4f}")
print(f"Wagner C: {result['wagner_C']:.4f}")
print(f"Wagner D: {result['wagner_D']:.4f}")
```

### 4.3 Multi-Temperature Prediction

```python
temperatures = [273.15, 298.15, 323.15, 348.15, 373.15]
results = model.predict(smiles='CCO', temperature=temperatures)

print("Temperature (K) | ln(P)")
print("-" * 25)
for T, ln_P in zip(temperatures, results['vapor_pressure']):
    print(f"{T:>13.2f} | {ln_P:.4f}")
```

**Expected**: Vapor pressure increases with temperature.

### 4.4 Batch Prediction

```python
smiles_list = ['CCO', 'CCCO', 'CCCCO', 'CC(C)O']  # Alcohols
temperature = 298.15

results = model.predict(smiles=smiles_list, temperature=temperature)

print(f"Temperature: {temperature} K")
print("\nSMILES          | ln(P)   | Tc (K)")
print("-" * 40)
for smi, ln_P, Tc in zip(smiles_list, 
                          results['vapor_pressure'], 
                          results['critical_temp']):
    print(f"{smi:<15} | {ln_P:>7.4f} | {Tc:>6.1f}")
```

**Expected**: Predictions for all molecules, Tc values positive.

---

## 5. Validation Scenarios

### 5.1 Physical Constraint Check

```python
# Tc should always be positive
assert all(results['critical_temp'] > 0), "Tc must be positive!"

# Vapor pressure should increase with temperature
temps = [280, 300, 320, 340]
vps = model.predict('CCO', temps)['vapor_pressure']
assert all(vps[i] < vps[i+1] for i in range(len(vps)-1)), \
    "VP should increase with T!"

print("✅ Physical constraints satisfied!")
```

### 5.2 Numerical Stability Check

```python
# Test near critical temperature
Tc_pred = model.predict('CCO', 300)['critical_temp']
T_near_Tc = Tc_pred - 1  # 1 K below Tc

try:
    result = model.predict('CCO', T_near_Tc)
    print(f"Near-Tc prediction succeeded: ln(P) = {result['vapor_pressure']}")
except Exception as e:
    print(f"❌ Numerical instability: {e}")
```

### 5.3 Invalid Input Handling

```python
# Test invalid SMILES
try:
    model.predict('INVALID_SMILES', 300)
except ValueError as e:
    print(f"✅ Invalid SMILES handled: {e}")

# Test invalid temperature
try:
    model.predict('CCO', -100)  # Negative temperature
except ValueError as e:
    print(f"✅ Invalid temperature handled: {e}")
```

---

## 6. Performance Benchmarks

### 6.1 Inference Speed

```python
import time

# Single molecule
start = time.time()
for _ in range(100):
    model.predict('CCO', 298.15)
single_time = (time.time() - start) / 100 * 1000

print(f"Single prediction: {single_time:.2f} ms")

# Batch of 100 molecules
smiles_batch = ['CCO'] * 100
start = time.time()
model.predict(smiles_batch, 298.15)
batch_time = (time.time() - start) * 1000

print(f"Batch of 100: {batch_time:.2f} ms")
print(f"Per-molecule (batch): {batch_time/100:.2f} ms")
```

**Expected**:
- Single prediction: < 100 ms
- Batch (100 molecules): < 1000 ms

### 6.2 Memory Usage

```python
import torch

if torch.cuda.is_available():
    torch.cuda.reset_peak_memory_stats()
    
    # Large batch
    smiles_batch = ['CCO'] * 128
    model.predict(smiles_batch, 298.15)
    
    peak_memory = torch.cuda.max_memory_allocated() / 1024**2
    print(f"Peak GPU memory: {peak_memory:.2f} MB")
```

---

## 7. Troubleshooting Guide

### Common Issues

| Issue | Solution |
|-------|----------|
| `ModuleNotFoundError: torch_geometric` | Install PyG with correct CUDA version |
| `CUDA out of memory` | Reduce batch size or use gradient accumulation |
| `Invalid SMILES` | Check SMILES validity with RDKit first |
| `NaN in loss` | Check learning rate, add gradient clipping |
| `Tc negative` | Verify Softplus activation in model |

### Debug Commands

```bash
# Check GPU
python -c "import torch; print(torch.cuda.is_available())"

# Check PyG installation
python -c "import torch_geometric; print(torch_geometric.__version__)"

# Check RDKit
python -c "from rdkit import Chem; print(Chem.MolFromSmiles('CCO'))"
```

---

## 8. Quick Test Commands

```bash
# Run all tests
pytest tests/ -v

# Run specific test
pytest tests/test_models/test_wagner.py -v

# Run with coverage
pytest tests/ --cov=vapor_pressure_gnn --cov-report=html

# Train on sample data
python scripts/train.py --config configs/training.yaml --max-epochs 10

# Evaluate model
python scripts/evaluate.py --checkpoint checkpoints/best_model.pt

# Make prediction
python scripts/predict.py --smiles "CCO" --temperature 298.15
```
