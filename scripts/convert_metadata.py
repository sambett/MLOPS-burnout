"""
Convert model metadata from pickle format to JSON format.

This script converts the best_model_metadata.pkl file to a JSON format
that is human-readable and can be version controlled.
"""

import joblib
import json
import sys
from pathlib import Path
from datetime import datetime

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from src.utils import save_json


def convert_metadata_to_json(
    pickle_path: str = "models/best_model_metadata.pkl",
    json_path: str = "models/metadata.json"
) -> None:
    """
    Convert metadata from pickle to JSON format.

    Args:
        pickle_path: Path to pickle metadata file
        json_path: Path to output JSON file
    """
    print(f"Loading metadata from {pickle_path}...")

    # Load pickle metadata
    metadata = joblib.load(pickle_path)

    # Create JSON-friendly structure
    json_metadata = {
        "model_metadata": {
            "model_name": metadata.get('model_name', 'Unknown'),
            "model_type": metadata.get('model_type', 'Unknown'),
            "training_date": metadata.get('timestamp', datetime.now().strftime('%Y-%m-%d %H:%M:%S')),
            "framework": "lightgbm",
            "framework_version": "4.0+",
            "python_version": "3.10+",
            "model_artifact": "best_model_final.pkl"
        },
        "performance_metrics": {
            "test_set": {
                "accuracy": metadata['metrics'].get('accuracy', 0.0),
                "precision": metadata['metrics'].get('precision', 0.0),
                "recall": metadata['metrics'].get('recall', 0.0),
                "f1_score": metadata['metrics'].get('f1_score', 0.0),
                "roc_auc": metadata['metrics'].get('roc_auc', 0.0)
            },
            "training_metrics": {
                "training_time_seconds": metadata.get('training_time', 0.0)
            }
        },
        "dataset_configuration": {
            "train_samples": metadata['dataset_info'].get('train_samples', 0),
            "test_samples": metadata['dataset_info'].get('test_samples', 0),
            "total_features": metadata['dataset_info'].get('n_features', 0),
            "target_variable": "Turnover Intention",
            "class_distribution_train": metadata['dataset_info'].get('target_distribution_train', {}),
            "class_distribution_test": metadata['dataset_info'].get('target_distribution_test', {}),
            "stratified_split": True,
            "random_state": 42
        },
        "hyperparameters": metadata.get('best_params', {}),
        "preprocessing_pipeline": "preprocessing_pipeline.pkl",
        "required_features": [
            "Stress Level",
            "Job Satisfaction",
            "Mental Health Absences",
            "Burnout Frequency",
            "Employee Type",
            "Department",
            "Workplace Factor",
            "Access to EAPs"
        ],
        "inference_specifications": {
            "input_format": "csv or json",
            "output_format": {
                "prediction": "0 (No Turnover) or 1 (Turnover)",
                "probability": "float [0.0, 1.0]",
                "confidence": "float [0.0, 1.0]",
                "risk_level": "Low, Medium, or High"
            }
        },
        "versioning": {
            "model_version": "1.0",
            "last_updated": metadata.get('timestamp', datetime.now().strftime('%Y-%m-%d')),
            "retrain_frequency": "quarterly",
            "drift_monitoring": "enabled"
        }
    }

    # Save as JSON
    save_json(json_metadata, json_path)
    print(f"✓ Metadata converted and saved to {json_path}")

    # Print summary
    print("\n" + "="*60)
    print("METADATA CONVERSION SUMMARY")
    print("="*60)
    print(f"Model: {json_metadata['model_metadata']['model_name']}")
    print(f"ROC-AUC: {json_metadata['performance_metrics']['test_set']['roc_auc']:.4f}")
    print(f"F1-Score: {json_metadata['performance_metrics']['test_set']['f1_score']:.4f}")
    print(f"Training Date: {json_metadata['model_metadata']['training_date']}")
    print("="*60)


def main():
    """Main function."""
    import argparse

    parser = argparse.ArgumentParser(description="Convert model metadata from pickle to JSON")
    parser.add_argument(
        "--pickle-path",
        type=str,
        default="models/best_model_metadata.pkl",
        help="Path to pickle metadata file"
    )
    parser.add_argument(
        "--json-path",
        type=str,
        default="models/metadata.json",
        help="Path to output JSON file"
    )

    args = parser.parse_args()

    convert_metadata_to_json(
        pickle_path=args.pickle_path,
        json_path=args.json_path
    )


if __name__ == "__main__":
    main()
