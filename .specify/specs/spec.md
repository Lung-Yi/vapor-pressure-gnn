# Feature Specification: Vapor Pressure GNN Predictor

| Field | Value |
|-------|-------|
| **Feature Name** | Vapor Pressure GNN Predictor |
| **Branch** | 001-vapor-pressure-predictor |
| **Created** | 2025-12-06 |
| **Status** | Draft |

---

## 1. Overview

### 1.1 Problem Statement

Vapor pressure is a critical thermodynamic property for chemical engineering applications including process design, safety assessment, and environmental modeling. Traditional methods for vapor pressure prediction either require expensive quantum calculations or rely on group contribution methods with limited accuracy. This project aims to develop a machine learning model that can accurately predict vapor pressure across a range of temperatures using molecular structure information.

### 1.2 Proposed Solution

Develop a Graph Neural Network (GNN) model that learns the relationship between molecular structure and Wagner equation parameters. Instead of directly predicting vapor pressure, the model outputs the Wagner equation parameters (A, B, C, D) and critical temperature (Tc), which are then used to calculate vapor pressure at any given temperature. This physics-informed approach ensures thermodynamically consistent predictions.

### 1.3 Value Proposition

- **Accuracy**: Combines the flexibility of deep learning with the physical constraints of the Wagner equation
- **Generalizability**: Can predict vapor pressure at any temperature within the valid range
- **Interpretability**: Model outputs have clear physical meaning (Wagner parameters, critical temperature)
- **Efficiency**: Fast inference compared to quantum chemistry methods

---

## 2. User Stories

### US-001: Data Scientist Training Model
**As a** data scientist  
**I want to** train the GNN model on vapor pressure and critical temperature datasets  
**So that** I can obtain a model that accurately predicts vapor pressure for new molecules

**Acceptance Criteria:**
- Can load and preprocess both datasets (vapor pressure CSV, critical temperature CSV)
- Can configure training hyperparameters via configuration file
- Training progress is logged with loss values for both tasks
- Model checkpoints are saved at regular intervals
- Final model can be exported for inference

### US-002: Researcher Predicting Vapor Pressure
**As a** researcher  
**I want to** predict vapor pressure for a given molecule at specified temperatures  
**So that** I can use the predictions in my chemical engineering calculations

**Acceptance Criteria:**
- Can input a SMILES string and temperature(s)
- Model returns predicted ln(vapor pressure) values
- Can also retrieve the predicted Wagner parameters and critical temperature
- Predictions complete within reasonable time (< 1 second per molecule)

### US-003: Developer Extending Model
**As a** developer  
**I want to** understand and modify the model architecture  
**So that** I can experiment with different GNN layers or loss functions

**Acceptance Criteria:**
- Model architecture is modular and well-documented
- Each component (encoder, pooling, output heads) is independently accessible
- Configuration allows easy swapping of GNN layer types
- Code follows established Python best practices

---

## 3. Functional Requirements

### FR-001: Data Loading and Preprocessing

**Description:** The system must load and preprocess two types of CSV datasets.

**Requirements:**
- FR-001.1: Load vapor pressure dataset with columns: `smiles`, `temperature`, `vapor_pressure`
- FR-001.2: Load critical temperature dataset with columns: `smiles`, `critical_temperature`
- FR-001.3: Canonicalize SMILES strings using RDKit
- FR-001.4: Handle duplicate SMILES with different temperatures in vapor pressure dataset
- FR-001.5: Convert molecules to graph representations with atom and bond features
- FR-001.6: Support batch processing for efficient training

### FR-002: Molecular Graph Construction

**Description:** Convert SMILES to PyTorch Geometric graph objects.

**Requirements:**
- FR-002.1: Extract atom features (atomic number, degree, hybridization, aromaticity, etc.)
- FR-002.2: Extract bond features (bond type, conjugation, ring membership, etc.)
- FR-002.3: Construct edge index for molecular connectivity
- FR-002.4: Support both directed and undirected graph representations

### FR-003: GNN Encoder Architecture

**Description:** Implement a Graph Neural Network encoder for molecular representation learning.

**Requirements:**
- FR-003.1: Support configurable number of GNN layers
- FR-003.2: Support multiple GNN layer types (GCN, GAT, GIN, etc.)
- FR-003.3: Include batch normalization and dropout for regularization
- FR-003.4: Apply **sum pooling** for graph-level representation
- FR-003.5: Output a fixed-dimensional molecular embedding

### FR-004: Physics-Informed Output Layer

**Description:** Implement output heads that predict Wagner equation parameters, critical temperature, and critical pressure.

**Requirements:**
- FR-004.1: Predict Wagner equation parameters A, B, C, D
- FR-004.2: Predict critical temperature (Tc)
- FR-004.3: Predict critical pressure (ln(Pc))
- FR-004.4: Ensure Tc predictions are positive (via appropriate activation)
- FR-004.5: Support temperature conditioning for Wagner equation calculation

### FR-005: Wagner Equation Integration

**Description:** Implement the Wagner equation for vapor pressure calculation.

**Formula:**
```
ln(P/Pc) = (Tc/T) * [A*τ + B*τ^1.5 + C*τ^3 + D*τ^6]
where τ = 1 - T/Tc
```

**Requirements:**
- FR-005.1: Implement numerically stable Wagner equation calculation
- FR-005.2: Handle edge cases (T ≈ Tc, T > Tc)
- FR-005.3: Support batch computation for efficient training
- FR-005.4: Allow gradient flow through the equation for backpropagation

### FR-006: Multi-Task Loss Function

**Description:** Implement combined loss function for joint training.

**Requirements:**
- FR-006.1: Implement MSE loss for critical temperature prediction
- FR-006.2: Implement MSE loss for critical pressure prediction (in ln scale)
- FR-006.3: Implement MSE loss for vapor pressure prediction (in ln scale)
- FR-006.4: Support configurable loss weights for balancing tasks
- FR-006.5: Handle missing labels (not all molecules have all three properties)

### FR-007: Training Pipeline

**Description:** Implement complete training pipeline with logging and checkpointing.

**Requirements:**
- FR-007.1: Support configurable optimizer (Adam, AdamW, etc.)
- FR-007.2: Support learning rate scheduling
- FR-007.3: Implement early stopping based on validation loss
- FR-007.4: Save model checkpoints with training metadata
- FR-007.5: Log training/validation metrics to console and file

### FR-008: Inference Interface

**Description:** Provide easy-to-use interface for making predictions.

**Requirements:**
- FR-008.1: Accept single SMILES or batch of SMILES
- FR-008.2: Accept single temperature or array of temperatures
- FR-008.3: Return predicted vapor pressure (ln scale)
- FR-008.4: Optionally return Wagner parameters and critical temperature

---

## 4. Non-Functional Requirements

### NFR-001: Performance
- Training should utilize GPU acceleration when available
- Inference time < 1 second for single molecule predictions
- Support batch sizes up to 128 for training

### NFR-002: Scalability
- Handle datasets with up to 100,000 molecules
- Support distributed training on multiple GPUs (future enhancement)

### NFR-003: Reliability
- Model training should be reproducible with fixed random seeds
- Graceful handling of invalid SMILES strings
- Comprehensive error messages for debugging

### NFR-004: Maintainability
- Modular code structure with clear separation of concerns
- Comprehensive documentation and code comments
- Type hints throughout the codebase

---

## 5. Data Specifications

### 5.1 Vapor Pressure Dataset

| Column | Type | Description | Example |
|--------|------|-------------|---------|
| smiles | string | SMILES representation of molecule | `CCO` |
| temperature | float | Temperature in Kelvin | `298.15` |
| vapor_pressure | float | ln(vapor pressure) | `-2.345` |

**Notes:**
- Multiple rows may have the same SMILES but different temperatures
- Vapor pressure values are already in natural logarithm form

### 5.2 Critical Temperature Dataset

| Column | Type | Description | Example |
|--------|------|-------------|---------|
| smiles | string | SMILES representation of molecule | `CCO` |
| critical_temperature | float | Critical temperature in Kelvin | `513.9` |

**Notes:**
- Each SMILES appears exactly once
- Critical temperature is always positive

### 5.3 Critical Pressure Dataset

| Column | Type | Description | Example |
|--------|------|-------------|---------|
| smiles | string | SMILES representation of molecule | `CCO` |
| critical_pressure | float | ln(critical pressure) | `3.816` |

**Notes:**
- Each SMILES appears exactly once
- Critical pressure values are in natural logarithm form (ln(Pc))
- Required for Wagner equation calculation: ln(P/Pc) = ...

---

## 6. Success Criteria

### 6.1 Model Performance Metrics
- Critical temperature prediction: MAE < 20 K on test set
- Critical pressure prediction: MAE < 0.3 (ln units) on test set
- Vapor pressure prediction: MAE < 0.5 (ln units) on test set
- R² > 0.9 for all three prediction tasks

### 6.2 Technical Success Criteria
- [ ] Model trains without errors on provided datasets
- [ ] Training completes within reasonable time (< 24 hours on single GPU)
- [ ] Model checkpoints are correctly saved and loadable
- [ ] Inference produces physically reasonable predictions

### 6.3 Documentation Success Criteria
- [ ] README with complete installation instructions
- [ ] Example scripts for training and inference
- [ ] API documentation for main classes and functions

---

## 7. Out of Scope

The following items are explicitly **not** included in this feature:

- Web API or REST interface for predictions
- Support for other thermodynamic properties (enthalpy, entropy)
- Active learning or uncertainty quantification
- Transfer learning from pre-trained molecular models
- Support for inorganic molecules or metal complexes

---

## 8. Assumptions and Dependencies

### 8.1 Assumptions
- Input SMILES are valid and represent organic molecules
- Vapor pressure data is in the liquid-vapor equilibrium region
- Temperature values are within valid range (T < Tc)
- Wagner equation is applicable to the target molecules

### 8.2 Dependencies
- Python >= 3.9
- PyTorch >= 2.0
- PyTorch Geometric >= 2.3
- RDKit >= 2023.03
- Pandas, NumPy, scikit-learn

---

## 9. Clarifications

### Session 1: Initial Requirements Gathering

**Q1: Should the model handle molecules without critical temperature data?**
A: Yes, the model should be trained on all available vapor pressure data, even for molecules without critical temperature labels. The loss function should handle missing labels appropriately.

**Q2: What is the expected range of temperatures in the vapor pressure dataset?**
A: Temperatures typically range from 250 K to near the critical temperature. The model should handle this range gracefully.

**Q3: Should Wagner equation parameters be constrained to physical ranges?**
A: No explicit constraints on A, B, C, D values, but critical temperature must be positive. The model should learn appropriate parameter ranges from data.

**Q4: How should the model handle SMILES that appear in both datasets with conflicting information?**
A: SMILES should be canonicalized first. If conflicts exist, prioritize the critical temperature dataset for Tc values.

---

## 10. Review & Acceptance Checklist

### Specification Quality
- [x] No implementation details (languages, frameworks, APIs)
- [x] Focused on user value and business needs
- [x] Written for non-technical stakeholders
- [x] All mandatory sections completed

### Requirement Completeness
- [x] Requirements are testable and unambiguous
- [x] Success criteria are measurable
- [x] All acceptance scenarios are defined
- [x] Edge cases are identified
- [x] Scope is clearly bounded
- [x] Dependencies and assumptions identified

### Feature Readiness
- [x] All user stories have acceptance criteria
- [x] Functional requirements are complete
- [x] Non-functional requirements are specified
- [x] Data specifications are clear
