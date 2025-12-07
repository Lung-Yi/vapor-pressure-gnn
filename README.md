# Vapor Pressure GNN

A Graph Neural Network (GNN) model for predicting vapor pressure using the physics-informed Wagner equation.

## Overview

This project implements a machine learning model that predicts vapor pressure across a range of temperatures using molecular structure information. Instead of directly predicting vapor pressure, the model outputs Wagner equation parameters (A, B, C, D) and critical temperature (Tc), which are then used to calculate vapor pressure at any given temperature. This physics-informed approach ensures thermodynamically consistent predictions.

### Key Features

- **Physics-Informed**: Combines deep learning with the Wagner equation for physically consistent predictions
- **Flexible**: Predicts vapor pressure at any temperature within the valid range
- **Interpretable**: Model outputs have clear physical meaning (Wagner parameters, critical temperature)
- **Efficient**: Fast inference compared to quantum chemistry methods
- **Modular**: Clean, well-documented codebase with clear separation of concerns

## Installation

### Prerequisites

- Python >= 3.9
- CUDA-capable GPU (optional, but recommended for training)

### Setup

1. Clone the repository:
```bash
git clone https://github.com/yourusername/vapor-pressure-gnn.git
cd vapor-pressure-gnn
```

2. Create a virtual environment:
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

3. Install PyTorch (choose the appropriate version for your system):
```bash
# For CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# For CPU only
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

4. Install PyTorch Geometric:
```bash
pip install torch-geometric
pip install torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-2.0.0+cu118.html
```

5. Install the package:
```bash
pip install -e .
```

## Data Format

### Vapor Pressure Dataset

CSV file with columns:
- `smiles`: SMILES representation of molecule (e.g., "CCO")
- `temperature`: Temperature in Kelvin (e.g., 298.15)
- `vapor_pressure`: Natural logarithm of vapor pressure (e.g., -2.345)

**Note**: Multiple rows can have the same SMILES but different temperatures.

Example:
```csv
smiles,temperature,vapor_pressure
CCO,298.15,-2.345
CCO,313.15,-1.876
CCCO,298.15,-3.421
```

### Critical Temperature Dataset

CSV file with columns:
- `smiles`: SMILES representation of molecule
- `critical_temperature`: Critical temperature in Kelvin (e.g., 513.9)

**Note**: Each SMILES appears exactly once.

Example:
```csv
smiles,critical_temperature
CCO,513.9
CCCO,536.7
```

## Quick Start

### Training a Model

1. Prepare your data in CSV format (see Data Format section)

2. Update configuration files in `configs/`:
   - `data.yaml`: Paths to your datasets
   - `model.yaml`: Model architecture settings
   - `training.yaml`: Training hyperparameters

3. Run training:
```bash
python scripts/train.py \
    --model-config configs/model.yaml \
    --training-config configs/training.yaml \
    --data-config configs/data.yaml \
    --output-dir checkpoints/run_001
```

### Making Predictions

#### Command Line

Predict vapor pressure for a single molecule:
```bash
python scripts/predict.py \
    --checkpoint checkpoints/best_model.pt \
    --smiles "CCO" \
    --temperature 298.15 313.15 333.15
```

Predict for multiple molecules:
```bash
python scripts/predict.py \
    --checkpoint checkpoints/best_model.pt \
    --smiles "CCO" "CCCO" "CCCCO" \
    --temperature 298.15 \
    --output predictions.csv \
    --verbose
```

#### Python API

```python
from vapor_pressure_gnn import load_model

# Load trained model
model = load_model('checkpoints/best_model.pt')

# Single prediction
result = model.predict(smiles='CCO', temperature=298.15)
print(f"ln(P) = {result['vapor_pressure']:.4f}")
print(f"Tc = {result['critical_temp']:.2f} K")

# Multiple temperatures
result = model.predict(
    smiles='CCO',
    temperature=[298.15, 313.15, 333.15]
)

# Batch prediction
results = model.predict(
    smiles=['CCO', 'CCCO', 'CCCCO'],
    temperature=298.15
)
```

## Model Architecture

### Components

1. **GNN Encoder**: Processes molecular graphs through multiple GNN layers
   - Supports GIN, GAT, and GCN layer types
   - Batch normalization and dropout for regularization
   - Sum pooling for graph-level representation

2. **Wagner Parameter Head**: Predicts Wagner equation parameters (A, B, C, D)

3. **Critical Temperature Head**: Predicts critical temperature (Tc)
   - Uses Softplus activation to ensure positive values

4. **Wagner Equation**: Computes vapor pressure from predicted parameters
   ```
   ln(P/Pc) = (Tc/T) * [A*τ + B*τ^1.5 + C*τ^3 + D*τ^6]
   where τ = 1 - T/Tc
   ```

### Training

The model is trained with a multi-task loss function:
- **Critical Temperature Loss**: MSE on predicted vs. true Tc (with masking for missing labels)
- **Vapor Pressure Loss**: MSE on predicted vs. true ln(vapor pressure)

## Configuration

### Model Configuration (`configs/model.yaml`)

```yaml
atom_dim: 31
bond_dim: 12

encoder:
  hidden_dim: 256
  num_layers: 4
  gnn_type: "gin"  # gin, gat, or gcn
  dropout: 0.1
  pooling: "sum"   # sum, mean, or max

wagner_head:
  hidden_dim: 128

tc_head:
  hidden_dim: 128
  tc_min: 100.0
```

### Training Configuration (`configs/training.yaml`)

```yaml
batch_size: 64
num_epochs: 100
learning_rate: 0.001
weight_decay: 0.0001

optimizer:
  type: "adam"

scheduler:
  type: "reduce_on_plateau"
  factor: 0.5
  patience: 10

loss:
  weight_tc: 1.0
  weight_vp: 1.0

early_stopping:
  enabled: true
  patience: 20

device: "cuda"  # cuda, cpu, or mps
seed: 42
```

## Project Structure

```
vapor_pressure_gnn/
├── configs/                   # Configuration files
│   ├── model.yaml
│   ├── training.yaml
│   └── data.yaml
├── src/vapor_pressure_gnn/    # Main package
│   ├── data/                  # Data loading and processing
│   ├── models/                # Model definitions
│   ├── training/              # Training utilities
│   └── utils/                 # General utilities
├── scripts/                   # Training and inference scripts
│   ├── train.py
│   └── predict.py
├── tests/                     # Unit tests
└── README.md
```

## Performance Metrics

The model is evaluated using:
- **MSE**: Mean Squared Error
- **MAE**: Mean Absolute Error
- **R²**: Coefficient of determination

Target performance:
- Critical temperature: MAE < 20 K, R² > 0.9
- Vapor pressure: MAE < 0.5 (ln units), R² > 0.9

## Development

### Running Tests

```bash
pytest tests/
```

### Code Style

The project follows PEP 8 guidelines and uses:
- `black` for code formatting
- `ruff` for linting
- Type hints throughout

## Citation

If you use this code in your research, please cite:

```bibtex
@software{vapor_pressure_gnn,
  title = {Vapor Pressure GNN: Physics-Informed Graph Neural Networks for Vapor Pressure Prediction},
  author = {Your Name},
  year = {2025},
  url = {https://github.com/yourusername/vapor-pressure-gnn}
}
```

## License

MIT License - see LICENSE file for details

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Acknowledgments

- Built with PyTorch and PyTorch Geometric
- Uses RDKit for molecular featurization
- Wagner equation implementation based on thermodynamic principles

## Contact

For questions or issues, please open an issue on GitHub or contact [your.email@example.com]

## Troubleshooting

### Common Issues

**ImportError: No module named 'torch_geometric'**
- Make sure you've installed PyTorch Geometric correctly
- Check that your PyTorch version matches the PyG installation

**CUDA out of memory**
- Reduce batch size in `training.yaml`
- Use gradient accumulation
- Switch to CPU with `device: "cpu"`

**Invalid SMILES errors**
- Check that your SMILES strings are valid using RDKit
- The model automatically skips invalid SMILES during dataset creation

**Poor prediction quality**
- Ensure your training data covers the temperature range of interest
- Check that the Wagner equation is appropriate for your molecules
- Consider increasing model capacity (hidden_dim, num_layers)
