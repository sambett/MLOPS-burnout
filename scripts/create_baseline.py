"""
Create baseline dataset for drift detection.

This script computes statistical summaries of the training data to serve as
a reference for detecting data drift in production.
"""

import pandas as pd
import numpy as np
import sys
import pickle
from pathlib import Path
from typing import Dict, Any

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from src.config import Config
from src.utils import setup_logging, ensure_directory

logger = setup_logging(level="INFO")


def compute_numeric_statistics(series: pd.Series) -> Dict[str, Any]:
    """
    Compute statistical summary for numeric feature.

    Args:
        series: Pandas Series with numeric data

    Returns:
        Dictionary with statistical measures
    """
    return {
        "mean": float(series.mean()),
        "std": float(series.std()),
        "min": float(series.min()),
        "max": float(series.max()),
        "median": float(series.median()),
        "q25": float(series.quantile(0.25)),
        "q75": float(series.quantile(0.75)),
        "skewness": float(series.skew()),
        "kurtosis": float(series.kurtosis()),
        "missing_count": int(series.isnull().sum()),
        "missing_percentage": float(series.isnull().sum() / len(series) * 100)
    }


def compute_categorical_statistics(series: pd.Series) -> Dict[str, Any]:
    """
    Compute statistical summary for categorical feature.

    Args:
        series: Pandas Series with categorical data

    Returns:
        Dictionary with statistical measures
    """
    value_counts = series.value_counts()
    value_proportions = series.value_counts(normalize=True)

    return {
        "unique_count": int(series.nunique()),
        "categories": list(series.unique()),
        "value_counts": value_counts.to_dict(),
        "value_proportions": {k: float(v) for k, v in value_proportions.items()},
        "mode": str(series.mode()[0]) if len(series.mode()) > 0 else None,
        "missing_count": int(series.isnull().sum()),
        "missing_percentage": float(series.isnull().sum() / len(series) * 100)
    }


def create_baseline_statistics(
    X_train_path: str,
    y_train_path: str,
    output_path: str
) -> Dict[str, Any]:
    """
    Create baseline statistics from training data.

    Args:
        X_train_path: Path to training features
        y_train_path: Path to training labels
        output_path: Path to save baseline statistics

    Returns:
        Baseline statistics dictionary
    """
    logger.info("="*80)
    logger.info("CREATING BASELINE DATASET FOR DRIFT DETECTION")
    logger.info("="*80)

    # Load training data
    logger.info(f"\nLoading training data from {X_train_path}")
    X_train = pd.read_csv(X_train_path)
    y_train = pd.read_csv(y_train_path).squeeze()

    logger.info(f"Training set shape: {X_train.shape}")
    logger.info(f"Training labels shape: {y_train.shape}")

    # Initialize baseline statistics
    baseline_stats = {
        "creation_timestamp": pd.Timestamp.now().isoformat(),
        "n_samples": len(X_train),
        "n_features": len(X_train.columns),
        "feature_statistics": {},
        "target_statistics": {}
    }

    # Compute feature statistics
    logger.info("\nComputing feature statistics...")

    for col in X_train.columns:
        logger.info(f"  Processing: {col}")

        # Determine if numeric or categorical
        if pd.api.types.is_numeric_dtype(X_train[col]):
            baseline_stats["feature_statistics"][col] = {
                "type": "numeric",
                "stats": compute_numeric_statistics(X_train[col])
            }
        else:
            baseline_stats["feature_statistics"][col] = {
                "type": "categorical",
                "stats": compute_categorical_statistics(X_train[col])
            }

    # Compute target statistics
    logger.info("\nComputing target variable statistics...")

    if pd.api.types.is_numeric_dtype(y_train):
        baseline_stats["target_statistics"] = {
            "type": "numeric",
            "stats": compute_numeric_statistics(y_train)
        }
    else:
        baseline_stats["target_statistics"] = {
            "type": "categorical",
            "stats": compute_categorical_statistics(y_train)
        }

    # Compute correlation matrix for numeric features
    logger.info("\nComputing correlation matrix...")
    numeric_cols = X_train.select_dtypes(include=[np.number]).columns

    if len(numeric_cols) > 0:
        corr_matrix = X_train[numeric_cols].corr()
        baseline_stats["correlation_matrix"] = corr_matrix.to_dict()

    # Save baseline statistics
    logger.info(f"\nSaving baseline statistics to {output_path}")
    output_path = Path(output_path)
    ensure_directory(output_path.parent)

    with open(output_path, 'wb') as f:
        pickle.dump(baseline_stats, f)

    logger.info("✓ Baseline statistics saved successfully")

    # Print summary
    logger.info("\n" + "="*80)
    logger.info("BASELINE STATISTICS SUMMARY")
    logger.info("="*80)
    logger.info(f"Total samples: {baseline_stats['n_samples']}")
    logger.info(f"Total features: {baseline_stats['n_features']}")
    logger.info(f"Numeric features: {sum(1 for f in baseline_stats['feature_statistics'].values() if f['type'] == 'numeric')}")
    logger.info(f"Categorical features: {sum(1 for f in baseline_stats['feature_statistics'].values() if f['type'] == 'categorical')}")
    logger.info("")
    logger.info("Target variable:")
    target_stats = baseline_stats["target_statistics"]["stats"]
    if baseline_stats["target_statistics"]["type"] == "categorical":
        logger.info(f"  Type: Categorical")
        logger.info(f"  Unique values: {target_stats['unique_count']}")
        logger.info(f"  Class distribution:")
        for category, proportion in target_stats["value_proportions"].items():
            count = target_stats["value_counts"][category]
            logger.info(f"    {category}: {count} ({proportion:.2%})")
    else:
        logger.info(f"  Type: Numeric")
        logger.info(f"  Mean: {target_stats['mean']:.4f}")
        logger.info(f"  Std: {target_stats['std']:.4f}")

    logger.info("="*80)

    return baseline_stats


def main():
    """Main function for command-line execution."""
    import argparse

    parser = argparse.ArgumentParser(description="Create baseline dataset for drift detection")
    parser.add_argument(
        "--X-train",
        type=str,
        default="data/processed/X_train.csv",
        help="Path to training features"
    )
    parser.add_argument(
        "--y-train",
        type=str,
        default="data/processed/y_train.csv",
        help="Path to training labels"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/reference/baseline_stats.pkl",
        help="Path to save baseline statistics"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to configuration file"
    )

    args = parser.parse_args()

    try:
        # Create baseline statistics
        baseline_stats = create_baseline_statistics(
            X_train_path=args.X_train,
            y_train_path=args.y_train,
            output_path=args.output
        )

        logger.info("\n✓ Baseline dataset creation completed successfully")
        sys.exit(0)

    except Exception as e:
        logger.error(f"\n✗ Baseline dataset creation failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
