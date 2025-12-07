#!/usr/bin/env python
"""Prediction script for vapor pressure GNN model."""

import argparse
import sys
from pathlib import Path
import numpy as np
from loguru import logger

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from vapor_pressure_gnn import load_model


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Predict vapor pressure using trained GNN model"
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint",
    )

    parser.add_argument(
        "--smiles",
        type=str,
        nargs="+",
        required=True,
        help="SMILES string(s) to predict",
    )

    parser.add_argument(
        "--temperature",
        type=float,
        nargs="+",
        required=True,
        help="Temperature(s) in Kelvin",
    )

    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda", "mps"],
        help="Device to run inference on",
    )

    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output file to save results (CSV format)",
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show detailed predictions",
    )

    return parser.parse_args()


def format_output(results: dict, verbose: bool = False) -> str:
    """Format prediction results for display.

    Args:
        results: Prediction results dictionary
        verbose: Whether to show detailed output

    Returns:
        Formatted string
    """
    lines = []
    lines.append("=" * 80)
    lines.append("Vapor Pressure Predictions")
    lines.append("=" * 80)

    # Handle single or multiple SMILES
    if isinstance(results['smiles'], str):
        smiles_list = [results['smiles']]
        vp_list = [results['vapor_pressure']]
        tc_list = [results['critical_temp']]
        wagner_params = {k: [v] for k, v in results['wagner_params'].items()}
    else:
        smiles_list = results['smiles']
        vp_list = results['vapor_pressure']
        tc_list = results['critical_temp']
        wagner_params = results['wagner_params']

    for i, smiles in enumerate(smiles_list):
        lines.append(f"\nMolecule {i + 1}: {smiles}")
        lines.append(f"  Critical Temperature: {tc_list[i]:.2f} K")

        if isinstance(vp_list[i], (list, np.ndarray)):
            # Multiple temperatures
            for j, vp in enumerate(vp_list[i]):
                p_actual = np.exp(vp)
                lines.append(
                    f"  Vapor Pressure: ln(P) = {vp:.4f}, "
                    f"P = {p_actual:.4e} (units depend on training data)"
                )
        else:
            # Single temperature
            vp = vp_list[i]
            p_actual = np.exp(vp)
            lines.append(f"  Vapor Pressure: ln(P) = {vp:.4f}, P = {p_actual:.4e}")

        if verbose:
            lines.append("  Wagner Parameters:")
            lines.append(f"    A = {wagner_params['A'][i]:.6f}")
            lines.append(f"    B = {wagner_params['B'][i]:.6f}")
            lines.append(f"    C = {wagner_params['C'][i]:.6f}")
            lines.append(f"    D = {wagner_params['D'][i]:.6f}")

    lines.append("=" * 80)

    return "\n".join(lines)


def save_results_csv(results: dict, output_path: str):
    """Save prediction results to CSV file.

    Args:
        results: Prediction results dictionary
        output_path: Path to save CSV file
    """
    import pandas as pd

    # Handle single or multiple SMILES
    if isinstance(results['smiles'], str):
        smiles_list = [results['smiles']]
        vp_list = [results['vapor_pressure']]
        tc_list = [results['critical_temp']]
        wagner_params = {k: [v] for k, v in results['wagner_params'].items()}
    else:
        smiles_list = results['smiles']
        vp_list = results['vapor_pressure']
        tc_list = results['critical_temp']
        wagner_params = results['wagner_params']

    # Create DataFrame
    data = {
        'smiles': smiles_list,
        'critical_temperature_K': tc_list,
        'ln_vapor_pressure': vp_list,
        'vapor_pressure': [np.exp(vp) for vp in vp_list],
        'wagner_A': wagner_params['A'],
        'wagner_B': wagner_params['B'],
        'wagner_C': wagner_params['C'],
        'wagner_D': wagner_params['D'],
    }

    df = pd.DataFrame(data)
    df.to_csv(output_path, index=False)

    logger.info(f"Results saved to {output_path}")


def main():
    """Main prediction function."""
    args = parse_args()

    logger.info("Loading model...")
    model = load_model(args.checkpoint, device=args.device)
    logger.info(f"Model loaded from {args.checkpoint}")
    logger.info(f"Using device: {args.device}")

    # Run prediction
    logger.info("\nRunning prediction...")
    logger.info(f"SMILES: {args.smiles}")
    logger.info(f"Temperature(s): {args.temperature} K")

    results = model.predict(args.smiles, args.temperature)

    # Display results
    output = format_output(results, verbose=args.verbose)
    print(output)

    # Save to file if specified
    if args.output:
        save_results_csv(results, args.output)


if __name__ == "__main__":
    main()
