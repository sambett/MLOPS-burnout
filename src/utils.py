"""
Utility functions for the ML pipeline.
"""

import logging
import json
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any, Union, Tuple, Optional
from datetime import datetime
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)


def setup_logging(log_file: Optional[str] = None, level: str = "INFO") -> logging.Logger:
    """
    Setup logging configuration.

    Args:
        log_file: Optional path to log file
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)

    Returns:
        Logger instance
    """
    log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    date_format = "%Y-%m-%d %H:%M:%S"

    # Create logger
    logger = logging.getLogger("ml_pipeline")
    logger.setLevel(getattr(logging, level.upper()))

    # ✅ FIX: Clear existing handlers to prevent duplicates
    if logger.handlers:
        logger.handlers.clear()

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(logging.Formatter(log_format, date_format))
    logger.addHandler(console_handler)

    # File handler (if log_file provided)
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(logging.Formatter(log_format, date_format))
        logger.addHandler(file_handler)

    return logger


def save_json(data: Dict[str, Any], filepath: str) -> None:
    """
    Save dictionary to JSON file.

    Args:
        data: Dictionary to save
        filepath: Path to output JSON file
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, default=str)

    logging.info(f"Saved JSON to {filepath}")


def load_json(filepath: str) -> Dict[str, Any]:
    """
    Load dictionary from JSON file.

    Args:
        filepath: Path to JSON file

    Returns:
        Dictionary loaded from JSON
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)

    logging.info(f"Loaded JSON from {filepath}")
    return data


def save_model(model: Any, filepath: str) -> None:
    """
    Save model using joblib.

    Args:
        model: Model object to save
        filepath: Path to save model
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, filepath)
    logging.info(f"Saved model to {filepath}")


def load_model(filepath: str) -> Any:
    """
    Load model using joblib.

    Args:
        filepath: Path to model file

    Returns:
        Loaded model object
    """
    model = joblib.load(filepath)
    logging.info(f"Loaded model from {filepath}")
    return model


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_pred_proba: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """
    Calculate classification metrics.

    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_pred_proba: Predicted probabilities (optional, for ROC-AUC)

    Returns:
        Dictionary of metrics
    """
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, zero_division=0),
    }

    # Calculate ROC-AUC if probabilities provided
    if y_pred_proba is not None:
        try:
            if len(y_pred_proba.shape) > 1:
                # Multi-class: use probability of positive class
                metrics["roc_auc"] = roc_auc_score(y_true, y_pred_proba[:, 1])
            else:
                # Binary: use probabilities directly
                metrics["roc_auc"] = roc_auc_score(y_true, y_pred_proba)
        except Exception as e:
            logging.warning(f"Could not calculate ROC-AUC: {e}")
            metrics["roc_auc"] = None

    return metrics


def generate_classification_report_dict(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_names: Optional[list] = None
) -> Dict[str, Any]:
    """
    Generate detailed classification report.

    Args:
        y_true: True labels
        y_pred: Predicted labels
        target_names: Names of target classes

    Returns:
        Classification report as dictionary
    """
    report = classification_report(
        y_true,
        y_pred,
        target_names=target_names,
        output_dict=True,
        zero_division=0
    )

    return report


def get_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """
    Calculate confusion matrix.

    Args:
        y_true: True labels
        y_pred: Predicted labels

    Returns:
        Confusion matrix
    """
    return confusion_matrix(y_true, y_pred)


def check_data_quality(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Perform basic data quality checks.

    Args:
        df: DataFrame to check

    Returns:
        Dictionary containing data quality metrics
    """
    quality_report = {
        "n_rows": len(df),
        "n_cols": len(df.columns),
        "missing_values": df.isnull().sum().to_dict(),
        "missing_percentage": (df.isnull().sum() / len(df) * 100).to_dict(),
        "duplicate_rows": df.duplicated().sum(),
        "duplicate_percentage": df.duplicated().sum() / len(df) * 100,
        "dtypes": df.dtypes.astype(str).to_dict(),
    }

    return quality_report


def ensure_directory(path: Union[str, Path]) -> Path:
    """
    Ensure directory exists, create if it doesn't.

    Args:
        path: Path to directory

    Returns:
        Path object
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_timestamp() -> str:
    """
    Get current timestamp as string.

    Returns:
        Timestamp in format YYYY-MM-DD_HH-MM-SS
    """
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def format_duration(seconds: float) -> str:
    """
    Format duration in seconds to human-readable string.

    Args:
        seconds: Duration in seconds

    Returns:
        Formatted duration string
    """
    if seconds < 60:
        return f"{seconds:.2f}s"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.2f}m"
    else:
        hours = seconds / 3600
        return f"{hours:.2f}h"


def load_data(filepath: str) -> pd.DataFrame:
    """
    Load data from CSV file.

    Args:
        filepath: Path to CSV file

    Returns:
        DataFrame
    """
    df = pd.read_csv(filepath)
    logging.info(f"Loaded data from {filepath}: {df.shape}")
    return df


def save_data(df: pd.DataFrame, filepath: str) -> None:
    """
    Save DataFrame to CSV file.

    Args:
        df: DataFrame to save
        filepath: Path to output CSV file
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(filepath, index=False)
    logging.info(f"Saved data to {filepath}: {df.shape}")


if __name__ == "__main__":
    # Example usage
    logger = setup_logging(level="INFO")
    logger.info("Utility functions module loaded")

    # Test metric calculation
    y_true = np.array([0, 1, 1, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 0, 0, 1])
    y_proba = np.array([[0.9, 0.1], [0.2, 0.8], [0.3, 0.7],
                        [0.8, 0.2], [0.6, 0.4], [0.1, 0.9]])

    metrics = calculate_metrics(y_true, y_pred, y_proba)
    print("Metrics:", metrics)
