"""
Inference pipeline for employee turnover prediction.

This module provides functions to load trained models and make predictions on new data.
"""

import pandas as pd
import numpy as np
import joblib
import logging
from pathlib import Path
from typing import Dict, Any, Union, Optional, Tuple
from datetime import datetime

from src.config import Config
from src.utils import load_model, load_json, setup_logging

logger = logging.getLogger(__name__)


class TurnoverPredictor:
    """Employee turnover prediction inference pipeline."""

    def __init__(self, config_path: str = "config/config.yaml"):
        """
        Initialize predictor with model and preprocessing pipeline.

        Args:
            config_path: Path to configuration file
        """
        self.config = Config(config_path)
        self.model = None
        self.preprocessing_pipeline = None
        self.metadata = None
        self._load_artifacts()

    def _load_artifacts(self) -> None:
        """Load model, preprocessing pipeline, and metadata."""
        # Load preprocessing pipeline
        pipeline_path = self.config.get('preprocessing.pipeline_path')
        self.preprocessing_pipeline = load_model(pipeline_path)
        logger.info(f"Loaded preprocessing pipeline from {pipeline_path}")

        # Load trained model
        model_path = self.config.get('model.artifact_path')
        self.model = load_model(model_path)
        logger.info(f"Loaded model from {model_path}")

        # Load metadata
        metadata_path = self.config.get('model.metadata_path')
        if Path(metadata_path).exists():
            self.metadata = load_json(metadata_path)
            logger.info(f"Loaded metadata from {metadata_path}")
        else:
            logger.warning(f"Metadata not found at {metadata_path}")

    def _validate_input(self, data: pd.DataFrame) -> None:
        """
        Validate input data format and features.

        Args:
            data: Input DataFrame

        Raises:
            ValueError: If input data is invalid
        """
        required_features = [
            "Stress Level",
            "Job Satisfaction",
            "Mental Health Absences",
            "Burnout Frequency",
            "Employee Type",
            "Department",
            "Workplace Factor",
            "Access to EAPs"
        ]

        # Check if all required features are present
        missing_features = set(required_features) - set(data.columns)
        if missing_features:
            raise ValueError(f"Missing required features: {missing_features}")

        # Check for missing values
        if data[required_features].isnull().any().any():
            raise ValueError("Input data contains missing values")

        logger.info(f"Input validation passed for {len(data)} samples")

    def preprocess(self, data: pd.DataFrame) -> np.ndarray:
        """
        Apply preprocessing pipeline to raw data.

        Args:
            data: Raw input DataFrame

        Returns:
            Preprocessed feature array
        """
        required_features = [
            "Stress Level",
            "Job Satisfaction",
            "Mental Health Absences",
            "Burnout Frequency",
            "Employee Type",
            "Department",
            "Workplace Factor",
            "Access to EAPs"
        ]

        X_raw = data[required_features].copy()
        X_processed = self.preprocessing_pipeline.transform(X_raw)

        logger.info(f"Preprocessed {len(data)} samples: {X_processed.shape}")
        return X_processed

    def predict(self, data: pd.DataFrame) -> np.ndarray:
        """
        Make binary predictions (0 or 1).

        Args:
            data: Input DataFrame with raw features

        Returns:
            Array of predictions (0 = No Turnover, 1 = Turnover)
        """
        self._validate_input(data)
        X_processed = self.preprocess(data)
        predictions = self.model.predict(X_processed)

        logger.info(f"Generated predictions for {len(data)} samples")
        return predictions

    def predict_proba(self, data: pd.DataFrame) -> np.ndarray:
        """
        Predict class probabilities.

        Args:
            data: Input DataFrame with raw features

        Returns:
            Array of shape (n_samples, 2) with probabilities [P(No), P(Yes)]
        """
        self._validate_input(data)
        X_processed = self.preprocess(data)
        probabilities = self.model.predict_proba(X_processed)

        logger.info(f"Generated probabilities for {len(data)} samples")
        return probabilities

    def predict_with_details(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Make predictions with detailed output including probabilities and risk levels.

        Args:
            data: Input DataFrame with raw features

        Returns:
            DataFrame with predictions, probabilities, and risk assessment
        """
        predictions = self.predict(data)
        probabilities = self.predict_proba(data)

        results = pd.DataFrame({
            'prediction_class': ['No Turnover' if p == 0 else 'Turnover Intended' for p in predictions],
            'prediction_numeric': predictions,
            'probability_no_turnover': probabilities[:, 0],
            'probability_turnover': probabilities[:, 1],
            'turnover_risk_score': probabilities[:, 1],  # Risk score = probability of turnover
            'prediction_timestamp': datetime.now().isoformat()
        })

        # Add risk level categorization
        results['risk_level'] = pd.cut(
            results['turnover_risk_score'],
            bins=[0, 0.33, 0.67, 1.0],
            labels=['Low', 'Medium', 'High'],
            include_lowest=True
        )

        # Add confidence score
        results['confidence'] = results[['probability_no_turnover', 'probability_turnover']].max(axis=1)

        logger.info(f"Generated detailed predictions for {len(data)} samples")
        return results

    def predict_single(self, employee_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Make prediction for a single employee.

        Args:
            employee_data: Dictionary with employee features

        Returns:
            Dictionary with prediction results
        """
        # Convert single record to DataFrame
        df = pd.DataFrame([employee_data])

        # Make prediction
        results = self.predict_with_details(df)

        # Convert to dictionary
        result_dict = results.iloc[0].to_dict()

        logger.info(f"Single prediction generated")
        return result_dict

    def predict_batch(
        self,
        data: pd.DataFrame,
        output_path: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Make predictions for a batch of employees.

        Args:
            data: DataFrame with employee data
            output_path: Optional path to save results

        Returns:
            DataFrame with predictions
        """
        results = self.predict_with_details(data)

        # Add employee IDs if present in input
        if 'Employee ID' in data.columns:
            results.insert(0, 'employee_id', data['Employee ID'].values)

        # Save results if output path provided
        if output_path:
            results.to_csv(output_path, index=False)
            logger.info(f"Saved batch predictions to {output_path}")

        return results

    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the loaded model.

        Returns:
            Dictionary with model metadata
        """
        info = {
            'model_type': self.config.get('model.type'),
            'model_path': self.config.get('model.artifact_path'),
            'preprocessing_pipeline_path': self.config.get('preprocessing.pipeline_path'),
        }

        if self.metadata:
            info.update(self.metadata)

        return info


def load_predictor(config_path: str = "config/config.yaml") -> TurnoverPredictor:
    """
    Load and return predictor instance.

    Args:
        config_path: Path to configuration file

    Returns:
        TurnoverPredictor instance
    """
    predictor = TurnoverPredictor(config_path)
    return predictor


if __name__ == "__main__":
    # Example usage
    setup_logging(level="INFO")

    # Load predictor
    predictor = load_predictor()

    # Example: Single employee prediction
    employee = {
        "Stress Level": 8,
        "Job Satisfaction": 2,
        "Mental Health Absences": 10,
        "Burnout Frequency": "Often",
        "Employee Type": "Registered Nurse",
        "Department": "ICU",
        "Workplace Factor": "Heavy Workload",
        "Access to EAPs": "No"
    }

    result = predictor.predict_single(employee)
    print("\nSingle Employee Prediction:")
    print(f"Prediction: {result['prediction_class']}")
    print(f"Risk Score: {result['turnover_risk_score']:.2%}")
    print(f"Risk Level: {result['risk_level']}")
    print(f"Confidence: {result['confidence']:.2%}")

    # Print model info
    print("\nModel Information:")
    model_info = predictor.get_model_info()
    for key, value in model_info.items():
        print(f"  {key}: {value}")
