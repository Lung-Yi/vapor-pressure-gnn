# Project Constitution: Vapor Pressure GNN Predictor

> This document establishes the governing principles and development guidelines for this project.
> All development decisions must align with these principles.

## 1. Core Principles

### 1.1 Scientific Rigor
- All model architectures must be grounded in established physical chemistry principles
- The Wagner equation integration must maintain thermodynamic consistency
- Model outputs must have clear physical interpretations
- Uncertainty quantification should be considered where applicable

### 1.2 Code Quality
- Follow PEP 8 style guidelines for Python code
- All functions must have docstrings with parameter descriptions and return types
- Use type hints throughout the codebase
- Maintain modular, single-responsibility design patterns

### 1.3 Reproducibility
- Random seeds must be configurable and logged
- All hyperparameters must be externalized to configuration files
- Training runs must be fully reproducible given the same configuration
- Model checkpoints must include all necessary metadata

### 1.4 Testing Standards
- Unit tests for all data processing functions
- Integration tests for the training pipeline
- Validation of physical constraints (e.g., positive critical temperature)
- Numerical stability tests for edge cases

## 2. Technical Constraints

### 2.1 Framework Requirements
- **Deep Learning**: PyTorch >= 2.0
- **Graph Neural Networks**: PyTorch Geometric
- **Molecular Processing**: RDKit for SMILES parsing and molecular featurization
- **Data Handling**: Pandas for CSV processing, NumPy for numerical operations

### 2.2 Model Architecture Constraints
- Graph neural network with sum pooling (NOT mean or max pooling)
- Physics-informed output layer based on Wagner equation
- Multi-task learning with shared GNN encoder
- Support for temperature as conditional input

### 2.3 Data Format Standards
- Input data must be CSV format with headers
- SMILES string
- Temperature in Kelvin (K)
- Vapor pressure values as natural logarithm (ln(P))

## 3. Development Workflow

### 3.1 Git Conventions
- Branch naming: `feature/`, `fix/`, `refactor/`
- Commit messages must be descriptive and reference relevant issues
- All PRs require passing tests before merge

### 3.2 Documentation Requirements
- README with installation and usage instructions
- API documentation for public interfaces
- Training configuration examples
- Model architecture diagrams

### 3.3 Performance Guidelines
- Training must be GPU-compatible (CUDA support)
- Batch processing for efficient data loading
- Memory-efficient graph construction
- Checkpoint saving for long training runs

## 4. Quality Gates

### 4.1 Before Planning Phase
- [ ] All scientific assumptions documented
- [ ] Data format specifications verified
- [ ] Wagner equation formulation confirmed

### 4.2 Before Implementation
- [ ] Architecture design reviewed
- [ ] Loss function formulations validated
- [ ] Test strategy defined

### 4.3 Before Release
- [ ] All tests passing
- [ ] Documentation complete
- [ ] Example notebooks provided
- [ ] Model performance benchmarked

## 5. Non-Negotiable Requirements

1. **Physical Consistency**: Critical temperature predictions must be positive
2. **Data Integrity**: No data leakage between train/validation/test splits
3. **Numerical Stability**: Wagner equation evaluation must handle edge cases
4. **Modularity**: Each component (encoder, decoder, loss) must be independently testable
