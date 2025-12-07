"""Complete vapor pressure prediction model."""

from typing import Dict, Union, List, Optional
import torch
import torch.nn as nn
from torch import Tensor
import numpy as np
from loguru import logger

from .gnn_encoder import GNNEncoder
from .output_heads import WagnerParameterHead, CriticalTemperatureHead, CriticalPressureHead
from .wagner import WagnerEquation
from ..utils.config import ModelConfig
from ..data.featurizer import MolecularFeaturizer


class VaporPressureGNN(nn.Module):
    """Complete GNN model for vapor pressure prediction.

    This model combines:
    1. GNN encoder for molecular representation learning
    2. Wagner parameter prediction head
    3. Critical temperature prediction head
    4. Critical pressure prediction head
    5. Wagner equation for vapor pressure calculation

    Args:
        config: Model configuration object

    Example:
        >>> config = ModelConfig()
        >>> model = VaporPressureGNN(config)
        >>> # Training forward pass
        >>> outputs = model(x, edge_index, edge_attr, batch, temperature)
        >>> # Inference
        >>> results = model.predict("CCO", 298.15)
    """

    def __init__(self, config: ModelConfig):
        super().__init__()

        self.config = config

        # GNN encoder
        self.encoder = GNNEncoder(
            atom_dim=config.atom_dim,
            bond_dim=config.bond_dim,
            hidden_dim=config.encoder.hidden_dim,
            num_layers=config.encoder.num_layers,
            gnn_type=config.encoder.gnn_type,
            dropout=config.encoder.dropout,
            pooling=config.encoder.pooling,
        )

        # Output heads
        self.wagner_head = WagnerParameterHead(
            input_dim=config.encoder.hidden_dim,
            hidden_dim=config.wagner_head.hidden_dim,
        )

        self.tc_head = CriticalTemperatureHead(
            input_dim=config.encoder.hidden_dim,
            hidden_dim=config.tc_head.hidden_dim,
            tc_min=config.tc_head.tc_min,
        )

        self.pc_head = CriticalPressureHead(
            input_dim=config.encoder.hidden_dim,
            hidden_dim=config.pc_head.hidden_dim,
        )

        # Wagner equation
        self.wagner_eq = WagnerEquation(eps=config.wagner.eps)

        # Featurizer for inference
        self.featurizer = None

        logger.info(f"Initialized {self.__class__.__name__}")
        logger.info(f"  Encoder: {self.encoder}")
        logger.info(f"  Total parameters: {self.count_parameters():,}")

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Tensor,
        batch: Tensor,
        temperature: Tensor,
    ) -> Dict[str, Tensor]:
        """Forward pass through the model.

        Args:
            x: Node features [num_nodes, atom_dim]
            edge_index: Edge indices [2, num_edges]
            edge_attr: Edge features [num_edges, bond_dim]
            batch: Batch assignment [num_nodes]
            temperature: Temperature values [batch_size]

        Returns:
            Dictionary containing:
                - vapor_pressure: Predicted ln(vapor pressure) [batch_size]
                - critical_temp: Predicted critical temperature [batch_size]
                - critical_pressure: Predicted ln(critical pressure) [batch_size]
                - wagner_A, wagner_B, wagner_C, wagner_D: Wagner parameters [batch_size]
                - embedding: Molecular embedding [batch_size, hidden_dim]
        """
        # Encode molecular graph to get molecular embedding
        mol_embed = self.encoder(x, edge_index, edge_attr, batch)  # [batch_size, hidden_dim]

        # Predict Wagner parameters
        A, B, C, D = self.wagner_head(mol_embed)  # Each [batch_size]

        # Predict critical temperature and pressure
        Tc = self.tc_head(mol_embed)  # [batch_size]
        ln_Pc = self.pc_head(mol_embed)  # [batch_size]

        # Compute vapor pressure using Wagner equation
        ln_P = self.wagner_eq(temperature, Tc, ln_Pc, A, B, C, D)  # [batch_size]

        return {
            'vapor_pressure': ln_P,
            'critical_temp': Tc,
            'critical_pressure': ln_Pc,
            'wagner_A': A,
            'wagner_B': B,
            'wagner_C': C,
            'wagner_D': D,
            'embedding': mol_embed,
        }

    @torch.no_grad()
    def predict(
        self,
        smiles: Union[str, List[str]],
        temperature: Union[float, np.ndarray, List[float]],
        device: Optional[str] = None,
    ) -> Dict[str, np.ndarray]:
        """Convenience method for inference on SMILES strings.

        Args:
            smiles: Single SMILES string or list of SMILES
            temperature: Single temperature or array of temperatures (K)
            device: Device to run inference on (default: model's device)

        Returns:
            Dictionary containing:
                - vapor_pressure: Predicted ln(vapor pressure)
                - critical_temp: Predicted critical temperature
                - wagner_params: Wagner parameters (A, B, C, D)
                - smiles: Input SMILES (canonicalized)

        Example:
            >>> model.predict("CCO", 298.15)
            >>> model.predict(["CCO", "CCCO"], [298.15, 313.15])
            >>> model.predict("CCO", [298.15, 313.15, 333.15])
        """
        self.eval()

        # Initialize featurizer if not already done
        if self.featurizer is None:
            self.featurizer = MolecularFeaturizer()

        # Determine device
        if device is None:
            device = next(self.parameters()).device

        # Handle single SMILES vs list
        if isinstance(smiles, str):
            smiles = [smiles]
            single_smiles = True
        else:
            single_smiles = False

        # Handle single temperature vs array
        if isinstance(temperature, (int, float)):
            temperature = np.array([temperature] * len(smiles))
            single_temp = True
        else:
            temperature = np.array(temperature)
            single_temp = True if len(smiles) == 1 else False

        # Featurize molecules
        graphs = self.featurizer.featurize_batch(smiles)

        # Filter out None (invalid SMILES)
        valid_indices = [i for i, g in enumerate(graphs) if g is not None]

        if len(valid_indices) == 0:
            raise ValueError("All SMILES are invalid")

        valid_graphs = [graphs[i] for i in valid_indices]
        valid_smiles = [smiles[i] for i in valid_indices]
        valid_temps = temperature[valid_indices] if len(temperature) > 1 else temperature

        # Convert to PyTorch Geometric batch
        from torch_geometric.data import Data, Batch

        data_list = []
        for graph in valid_graphs:
            data = Data(
                x=torch.from_numpy(graph.node_features).to(device),
                edge_index=torch.from_numpy(graph.edge_index).to(device),
                edge_attr=torch.from_numpy(graph.edge_features).to(device),
            )
            data_list.append(data)

        batch_data = Batch.from_data_list(data_list)

        # Convert temperature to tensor
        temp_tensor = torch.tensor(valid_temps, dtype=torch.float32, device=device)

        # Forward pass
        outputs = self.forward(
            batch_data.x,
            batch_data.edge_index,
            batch_data.edge_attr,
            batch_data.batch,
            temp_tensor,
        )

        # Convert to numpy
        result = {
            'vapor_pressure': outputs['vapor_pressure'].cpu().numpy(),
            'critical_temp': outputs['critical_temp'].cpu().numpy(),
            'wagner_params': {
                'A': outputs['wagner_A'].cpu().numpy(),
                'B': outputs['wagner_B'].cpu().numpy(),
                'C': outputs['wagner_C'].cpu().numpy(),
                'D': outputs['wagner_D'].cpu().numpy(),
            },
            'smiles': valid_smiles,
        }

        # If single SMILES and single temperature, return scalars
        if single_smiles and single_temp:
            result['vapor_pressure'] = float(result['vapor_pressure'][0])
            result['critical_temp'] = float(result['critical_temp'][0])
            result['wagner_params'] = {
                k: float(v[0]) for k, v in result['wagner_params'].items()
            }
            result['smiles'] = result['smiles'][0]

        return result

    def count_parameters(self) -> int:
        """Count total number of trainable parameters.

        Returns:
            Number of trainable parameters
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_model_summary(self) -> str:
        """Get a summary of model architecture.

        Returns:
            String summary of the model
        """
        lines = []
        lines.append("=" * 80)
        lines.append(f"{self.__class__.__name__} Summary")
        lines.append("=" * 80)
        lines.append(f"GNN Encoder: {self.encoder}")
        lines.append(f"Total parameters: {self.count_parameters():,}")
        lines.append("=" * 80)

        return "\n".join(lines)

    def __repr__(self) -> str:
        """String representation."""
        return (
            f"{self.__class__.__name__}("
            f"gnn={self.config.encoder.gnn_type}, "
            f"layers={self.config.encoder.num_layers}, "
            f"hidden_dim={self.config.encoder.hidden_dim})"
        )
