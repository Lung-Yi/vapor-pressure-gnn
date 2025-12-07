"""Tests for molecular featurization."""

import pytest
import numpy as np
from rdkit import Chem

from vapor_pressure_gnn.data.featurizer import (
    MolecularFeaturizer,
    get_atom_features,
    get_bond_features,
    one_hot_encoding,
    ATOM_FEATURES,
    BOND_FEATURES,
)


class TestOneHotEncoding:
    """Tests for one-hot encoding function."""

    def test_valid_encoding(self):
        """Test one-hot encoding with valid value."""
        encoding = one_hot_encoding(2, 5)
        expected = np.array([0, 0, 1, 0, 0], dtype=np.float32)
        np.testing.assert_array_equal(encoding, expected)

    def test_zero_encoding(self):
        """Test one-hot encoding with zero value."""
        encoding = one_hot_encoding(0, 5)
        expected = np.array([1, 0, 0, 0, 0], dtype=np.float32)
        np.testing.assert_array_equal(encoding, expected)

    def test_out_of_range(self):
        """Test one-hot encoding with out-of-range value."""
        encoding = one_hot_encoding(10, 5)
        expected = np.array([0, 0, 0, 0, 1], dtype=np.float32)  # Last position
        np.testing.assert_array_equal(encoding, expected)

    def test_negative_value(self):
        """Test one-hot encoding with negative value."""
        encoding = one_hot_encoding(-1, 5)
        expected = np.array([0, 0, 0, 0, 1], dtype=np.float32)  # Last position
        np.testing.assert_array_equal(encoding, expected)


class TestAtomFeatures:
    """Tests for atom feature extraction."""

    def test_carbon_atom(self):
        """Test feature extraction for carbon atom."""
        mol = Chem.MolFromSmiles("C")
        mol = Chem.AddHs(mol)
        atom = mol.GetAtomWithIdx(0)
        features = get_atom_features(atom)

        # Check dimension
        assert features.shape == (31,)
        assert features.dtype == np.float32

        # Carbon should be encoded at position 0 in atomic number
        assert features[0] == 1.0

    def test_nitrogen_atom(self):
        """Test feature extraction for nitrogen atom."""
        mol = Chem.MolFromSmiles("N")
        mol = Chem.AddHs(mol)
        atom = mol.GetAtomWithIdx(0)
        features = get_atom_features(atom)

        # Nitrogen should be encoded at position 1 in atomic number
        assert features[1] == 1.0

    def test_oxygen_atom(self):
        """Test feature extraction for oxygen atom."""
        mol = Chem.MolFromSmiles("O")
        mol = Chem.AddHs(mol)
        atom = mol.GetAtomWithIdx(0)
        features = get_atom_features(atom)

        # Oxygen should be encoded at position 2 in atomic number
        assert features[2] == 1.0

    def test_aromatic_carbon(self):
        """Test feature extraction for aromatic carbon in benzene."""
        mol = Chem.MolFromSmiles("c1ccccc1")  # Benzene
        mol = Chem.AddHs(mol)
        atom = mol.GetAtomWithIdx(0)
        features = get_atom_features(atom)

        # Check dimension
        assert features.shape == (31,)

        # Should be aromatic (position 24 in full feature vector)
        # atomic(11) + degree(7) + charge(1) + hybrid(5) + aromatic(1)
        aromatic_idx = 11 + 7 + 1 + 5
        assert features[aromatic_idx] == 1.0

    def test_feature_dimensions(self):
        """Test that atom features have correct total dimension."""
        mol = Chem.MolFromSmiles("CCO")  # Ethanol
        mol = Chem.AddHs(mol)

        for atom in mol.GetAtoms():
            features = get_atom_features(atom)
            expected_dim = sum(ATOM_FEATURES.values())
            assert features.shape == (expected_dim,)
            assert expected_dim == 31


class TestBondFeatures:
    """Tests for bond feature extraction."""

    def test_single_bond(self):
        """Test feature extraction for single bond."""
        mol = Chem.MolFromSmiles("CC")
        bond = mol.GetBondWithIdx(0)
        features = get_bond_features(bond)

        # Check dimension
        assert features.shape == (12,)
        assert features.dtype == np.float32

        # Single bond should be encoded at position 0
        assert features[0] == 1.0

    def test_double_bond(self):
        """Test feature extraction for double bond."""
        mol = Chem.MolFromSmiles("C=C")
        bond = mol.GetBondWithIdx(0)
        features = get_bond_features(bond)

        # Double bond should be encoded at position 1
        assert features[1] == 1.0

    def test_triple_bond(self):
        """Test feature extraction for triple bond."""
        mol = Chem.MolFromSmiles("C#C")
        bond = mol.GetBondWithIdx(0)
        features = get_bond_features(bond)

        # Triple bond should be encoded at position 2
        assert features[2] == 1.0

    def test_aromatic_bond(self):
        """Test feature extraction for aromatic bond."""
        mol = Chem.MolFromSmiles("c1ccccc1")  # Benzene
        bond = mol.GetBondWithIdx(0)
        features = get_bond_features(bond)

        # Aromatic bond should be encoded at position 3
        assert features[3] == 1.0

    def test_feature_dimensions(self):
        """Test that bond features have correct total dimension."""
        mol = Chem.MolFromSmiles("CCO")  # Ethanol

        for bond in mol.GetBonds():
            features = get_bond_features(bond)
            expected_dim = sum(BOND_FEATURES.values())
            assert features.shape == (expected_dim,)
            assert expected_dim == 12


class TestMolecularFeaturizer:
    """Tests for MolecularFeaturizer class."""

    def setup_method(self):
        """Set up test fixtures."""
        self.featurizer = MolecularFeaturizer()

    def test_initialization(self):
        """Test featurizer initialization."""
        assert self.featurizer.atom_dim == 31
        assert self.featurizer.bond_dim == 12

    def test_get_feature_dims(self):
        """Test get_feature_dims method."""
        atom_dim, bond_dim = self.featurizer.get_feature_dims()
        assert atom_dim == 31
        assert bond_dim == 12

    def test_canonicalize_smiles(self):
        """Test SMILES canonicalization."""
        # Different representations of ethanol
        smiles1 = "CCO"
        smiles2 = "OCC"
        smiles3 = "C(C)O"

        canon1 = self.featurizer.canonicalize_smiles(smiles1)
        canon2 = self.featurizer.canonicalize_smiles(smiles2)
        canon3 = self.featurizer.canonicalize_smiles(smiles3)

        # All should canonicalize to the same SMILES
        assert canon1 == canon2 == canon3
        assert canon1 is not None

    def test_canonicalize_invalid_smiles(self):
        """Test canonicalization with invalid SMILES."""
        invalid_smiles = "XYZ123"
        result = self.featurizer.canonicalize_smiles(invalid_smiles)
        assert result is None

    def test_featurize_ethanol(self):
        """Test featurization of ethanol (CCO)."""
        smiles = "CCO"
        graph = self.featurizer.featurize(smiles)

        assert graph is not None
        assert graph.smiles == "CCO"
        # Ethanol has 3 heavy atoms + 6 hydrogens = 9 atoms (with explicit H)
        assert graph.num_atoms == 9
        # 2 bonds between heavy atoms + 6 C-H/O-H bonds = 8 bonds
        assert graph.num_bonds == 8
        # Undirected graph: 2 * num_bonds edges
        assert graph.edge_index.shape == (2, 16)
        assert graph.node_features.shape == (9, 31)
        assert graph.edge_features.shape == (16, 12)

    def test_featurize_benzene(self):
        """Test featurization of benzene (c1ccccc1)."""
        smiles = "c1ccccc1"
        graph = self.featurizer.featurize(smiles)

        assert graph is not None
        assert graph.smiles == "c1ccccc1"
        # Benzene has 6 carbons + 6 hydrogens = 12 atoms
        assert graph.num_atoms == 12
        # 6 aromatic bonds + 6 C-H bonds = 12 bonds
        assert graph.num_bonds == 12
        # Undirected graph: 2 * 12 = 24 edges
        assert graph.edge_index.shape == (2, 24)
        assert graph.node_features.shape == (12, 31)
        assert graph.edge_features.shape == (24, 12)

    def test_featurize_methane(self):
        """Test featurization of methane (C)."""
        smiles = "C"
        graph = self.featurizer.featurize(smiles)

        assert graph is not None
        assert graph.smiles == "C"
        # Methane has 1 carbon + 4 hydrogens = 5 atoms
        assert graph.num_atoms == 5
        # 4 C-H bonds
        assert graph.num_bonds == 4
        assert graph.edge_index.shape == (2, 8)
        assert graph.node_features.shape == (5, 31)
        assert graph.edge_features.shape == (8, 12)

    def test_featurize_water(self):
        """Test featurization of water (O)."""
        smiles = "O"
        graph = self.featurizer.featurize(smiles)

        assert graph is not None
        assert graph.smiles == "O"
        # Water has 1 oxygen + 2 hydrogens = 3 atoms
        assert graph.num_atoms == 3
        # 2 O-H bonds
        assert graph.num_bonds == 2
        assert graph.edge_index.shape == (2, 4)
        assert graph.node_features.shape == (3, 31)
        assert graph.edge_features.shape == (4, 12)

    def test_featurize_invalid_smiles(self):
        """Test featurization with invalid SMILES."""
        invalid_smiles = "XYZ123"
        graph = self.featurizer.featurize(invalid_smiles)
        assert graph is None

    def test_featurize_empty_smiles(self):
        """Test featurization with empty SMILES."""
        graph = self.featurizer.featurize("")
        assert graph is None

    def test_featurize_batch(self):
        """Test batch featurization."""
        smiles_list = ["CCO", "c1ccccc1", "C", "INVALID"]
        graphs = self.featurizer.featurize_batch(smiles_list)

        assert len(graphs) == 4
        assert graphs[0] is not None  # Ethanol
        assert graphs[1] is not None  # Benzene
        assert graphs[2] is not None  # Methane
        assert graphs[3] is None  # Invalid

    def test_featurize_batch_empty(self):
        """Test batch featurization with empty list."""
        graphs = self.featurizer.featurize_batch([])
        assert len(graphs) == 0

    def test_edge_index_bidirectional(self):
        """Test that edge index contains both directions."""
        smiles = "CC"  # Ethane
        graph = self.featurizer.featurize(smiles)

        assert graph is not None
        edge_index = graph.edge_index

        # Check that for each edge (i, j), there's also (j, i)
        edges = set(zip(edge_index[0], edge_index[1]))

        for i, j in edges:
            assert (j, i) in edges, f"Missing reverse edge for ({i}, {j})"

    def test_feature_dtypes(self):
        """Test that features have correct data types."""
        smiles = "CCO"
        graph = self.featurizer.featurize(smiles)

        assert graph is not None
        assert graph.node_features.dtype == np.float32
        assert graph.edge_features.dtype == np.float32
        assert graph.edge_index.dtype == np.int64

    def test_known_molecules(self):
        """Test featurization of known molecules."""
        test_molecules = {
            "water": "O",
            "methane": "C",
            "ethanol": "CCO",
            "benzene": "c1ccccc1",
            "acetone": "CC(=O)C",
            "acetic_acid": "CC(=O)O",
        }

        for name, smiles in test_molecules.items():
            graph = self.featurizer.featurize(smiles)
            assert graph is not None, f"Failed to featurize {name} ({smiles})"
            assert graph.node_features.shape[1] == 31
            assert graph.edge_features.shape[1] == 12
            assert graph.num_atoms > 0
