"""
Data preprocessing pipeline for mental health turnover prediction.

This module contains functions to preprocess raw data and create the
preprocessing pipeline used for training and inference.
"""

import pandas as pd
import numpy as np
import joblib
import logging
from pathlib import Path
from typing import Tuple, Optional, Dict, Any

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from src.config import Config
from src.utils import setup_logging, save_data, load_data, ensure_directory

logger = logging.getLogger(__name__)


class MentalHealthPreprocessor:
    """Preprocessing pipeline for mental health turnover data."""

    def __init__(self, config_path: str = "config/config.yaml"):
        """
        Initialize preprocessor with configuration.

        Args:
            config_path: Path to configuration file
        """
        self.config = Config(config_path)
        self.pipeline = None
        self.feature_names_out = None

    def load_raw_data(self, data_path: Optional[str] = None) -> pd.DataFrame:
        """
        Load raw data from CSV file.

        Args:
            data_path: Path to raw data file (optional, uses config if not provided)

        Returns:
            Raw DataFrame
        """
        if data_path is None:
            data_path = self.config.get('data.raw_data_path')

        df = load_data(data_path)
        logger.info(f"Loaded raw data: {df.shape}")

        return df

    def validate_raw_data(self, df: pd.DataFrame) -> None:
        """
        Validate raw data before preprocessing.

        Args:
            df: Raw DataFrame

        Raises:
            ValueError: If data validation fails
        """
        # Check for required columns
        required_columns = [
            "Stress Level",
            "Job Satisfaction",
            "Mental Health Absences",
            "Burnout Frequency",
            "Employee Type",
            "Department",
            "Workplace Factor",
            "Access to EAPs",
            "Turnover Intention"
        ]

        missing_cols = set(required_columns) - set(df.columns)
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")

        # Check for missing values
        if df[required_columns].isnull().any().any():
            missing_info = df[required_columns].isnull().sum()
            logger.warning(f"Missing values detected:\n{missing_info[missing_info > 0]}")

        # Check for duplicates
        dup_count = df.duplicated().sum()
        if dup_count > 0:
            logger.warning(f"Found {dup_count} duplicate rows")

        logger.info("Raw data validation completed")

    def create_preprocessing_pipeline(self) -> ColumnTransformer:
        """
        Create sklearn preprocessing pipeline.

        Returns:
            ColumnTransformer pipeline
        """
        # Get feature groups from config
        numeric_features = self.config.get('preprocessing.numeric_features')
        ordinal_features = self.config.get('preprocessing.ordinal_features')
        nominal_features = self.config.get('preprocessing.nominal_features')
        binary_features = self.config.get('preprocessing.binary_features')

        # Define transformers
        transformers = []

        # 1. Numeric features: StandardScaler
        if numeric_features:
            numeric_transformer = StandardScaler()
            transformers.append(('num', numeric_transformer, numeric_features))
            logger.info(f"Numeric features ({len(numeric_features)}): {numeric_features}")

        # 2. Ordinal features: OrdinalEncoder
        if ordinal_features:
            # Burnout Frequency: Never < Occasionally < Often
            ordinal_transformer = OrdinalEncoder(
                categories=[['Never', 'Occasionally', 'Often']],
                handle_unknown='use_encoded_value',
                unknown_value=-1
            )
            transformers.append(('ord', ordinal_transformer, ordinal_features))
            logger.info(f"Ordinal features ({len(ordinal_features)}): {ordinal_features}")

        # 3. Nominal features: OneHotEncoder
        if nominal_features:
            nominal_transformer = OneHotEncoder(
                drop='first',  # Drop first category to avoid multicollinearity
                sparse_output=False,
                handle_unknown='ignore'
            )
            transformers.append(('nom', nominal_transformer, nominal_features))
            logger.info(f"Nominal features ({len(nominal_features)}): {nominal_features}")

        # 4. Binary features: OrdinalEncoder
        if binary_features:
            binary_transformer = OrdinalEncoder(
                categories=[['No', 'Yes']],
                handle_unknown='use_encoded_value',
                unknown_value=-1
            )
            transformers.append(('bin', binary_transformer, binary_features))
            logger.info(f"Binary features ({len(binary_features)}): {binary_features}")

        # Create ColumnTransformer
        pipeline = ColumnTransformer(
            transformers=transformers,
            remainder='drop',  # Drop any columns not specified
            verbose_feature_names_out=False
        )

        logger.info(f"Created preprocessing pipeline with {len(transformers)} transformers")
        return pipeline

    def split_data(
        self,
        df: pd.DataFrame,
        target_col: str = "Turnover Intention",
        test_size: Optional[float] = None,
        random_state: Optional[int] = None,
        stratify: Optional[bool] = None
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Split data into train and test sets.

        Args:
            df: Input DataFrame
            target_col: Name of target column
            test_size: Proportion of test set (uses config if not provided)
            random_state: Random seed (uses config if not provided)
            stratify: Whether to stratify split (uses config if not provided)

        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        # Get parameters from config if not provided
        if test_size is None:
            test_size = self.config.get('preprocessing.test_size')
        if random_state is None:
            random_state = self.config.get('preprocessing.random_state')
        if stratify is None:
            stratify = self.config.get('preprocessing.stratify')

        # Separate features and target
        feature_cols = [col for col in df.columns if col != target_col and col != 'Employee ID']
        X = df[feature_cols].copy()
        y = df[target_col].copy()

        # Encode target variable (No -> 0, Yes -> 1)
        y = y.map({'No': 0, 'Yes': 1})

        # Split data
        stratify_array = y if stratify else None

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=random_state,
            stratify=stratify_array
        )

        logger.info(f"Data split completed:")
        logger.info(f"  Train set: {X_train.shape[0]} samples")
        logger.info(f"  Test set: {X_test.shape[0]} samples")
        logger.info(f"  Train class distribution: {y_train.value_counts().to_dict()}")
        logger.info(f"  Test class distribution: {y_test.value_counts().to_dict()}")

        return X_train, X_test, y_train, y_test

    def fit_transform(
        self,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Fit preprocessing pipeline on training data and transform both train and test.

        Args:
            X_train: Training features
            X_test: Test features

        Returns:
            Tuple of (X_train_processed, X_test_processed)
        """
        # Create pipeline if not exists
        if self.pipeline is None:
            self.pipeline = self.create_preprocessing_pipeline()

        # Fit on training data
        X_train_processed = self.pipeline.fit_transform(X_train)
        logger.info(f"Fitted pipeline on training data")
        logger.info(f"  Input shape: {X_train.shape}")
        logger.info(f"  Output shape: {X_train_processed.shape}")

        # Transform test data
        X_test_processed = self.pipeline.transform(X_test)
        logger.info(f"Transformed test data")
        logger.info(f"  Input shape: {X_test.shape}")
        logger.info(f"  Output shape: {X_test_processed.shape}")

        # Store feature names
        try:
            self.feature_names_out = self.pipeline.get_feature_names_out()
            logger.info(f"Generated {len(self.feature_names_out)} feature names")
        except Exception as e:
            logger.warning(f"Could not get feature names: {e}")

        return X_train_processed, X_test_processed

    def save_pipeline(self, output_path: Optional[str] = None) -> None:
        """
        Save fitted preprocessing pipeline.

        Args:
            output_path: Path to save pipeline (uses config if not provided)
        """
        if self.pipeline is None:
            raise ValueError("Pipeline not fitted yet. Call fit_transform first.")

        if output_path is None:
            output_path = self.config.get('preprocessing.pipeline_path')

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        joblib.dump(self.pipeline, output_path)
        logger.info(f"Saved preprocessing pipeline to {output_path}")

    def save_processed_data(
        self,
        X_train: np.ndarray,
        X_test: np.ndarray,
        y_train: pd.Series,
        y_test: pd.Series
    ) -> None:
        """
        Save processed data to CSV files.

        Args:
            X_train: Processed training features
            X_test: Processed test features
            y_train: Training labels
            y_test: Test labels
        """
        # Get output paths from config
        paths = self.config.get('data.processed_data')

        # Convert arrays to DataFrames
        feature_names = self.feature_names_out if self.feature_names_out is not None else None
        X_train_df = pd.DataFrame(X_train, columns=feature_names)
        X_test_df = pd.DataFrame(X_test, columns=feature_names)

        # Save files
        save_data(X_train_df, paths['X_train'])
        save_data(X_test_df, paths['X_test'])
        save_data(pd.DataFrame(y_train, columns=['Turnover Intention']), paths['y_train'])
        save_data(pd.DataFrame(y_test, columns=['Turnover Intention']), paths['y_test'])

        logger.info("Saved all processed data files")


def preprocess_data(
    config_path: str = "config/config.yaml",
    save_outputs: bool = True
) -> Tuple[np.ndarray, np.ndarray, pd.Series, pd.Series]:
    """
    Complete preprocessing pipeline: load, validate, split, transform, save.

    Args:
        config_path: Path to configuration file
        save_outputs: Whether to save processed data and pipeline

    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    logger.info("="*80)
    logger.info("STARTING DATA PREPROCESSING PIPELINE")
    logger.info("="*80)

    # Initialize preprocessor
    preprocessor = MentalHealthPreprocessor(config_path)

    # 1. Load raw data
    logger.info("\n[Step 1/5] Loading raw data...")
    df = preprocessor.load_raw_data()

    # 2. Validate raw data
    logger.info("\n[Step 2/5] Validating raw data...")
    preprocessor.validate_raw_data(df)

    # 3. Split data
    logger.info("\n[Step 3/5] Splitting data into train/test...")
    X_train, X_test, y_train, y_test = preprocessor.split_data(df)

    # 4. Fit and transform
    logger.info("\n[Step 4/5] Fitting preprocessing pipeline...")
    X_train_processed, X_test_processed = preprocessor.fit_transform(X_train, X_test)

    # 5. Save outputs
    if save_outputs:
        logger.info("\n[Step 5/5] Saving processed data and pipeline...")
        preprocessor.save_pipeline()
        preprocessor.save_processed_data(
            X_train_processed,
            X_test_processed,
            y_train,
            y_test
        )

    logger.info("\n" + "="*80)
    logger.info("PREPROCESSING PIPELINE COMPLETED SUCCESSFULLY")
    logger.info("="*80)
    logger.info(f"Training set: {X_train_processed.shape}")
    logger.info(f"Test set: {X_test_processed.shape}")
    logger.info(f"Features: {X_train_processed.shape[1]}")
    logger.info("="*80)

    return X_train_processed, X_test_processed, y_train, y_test


def main():
    """Main function for command-line execution."""
    import argparse

    parser = argparse.ArgumentParser(description="Preprocess mental health turnover data")
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Don't save processed data and pipeline"
    )

    args = parser.parse_args()

    # Setup logging
    setup_logging(level="INFO")

    # Run preprocessing
    preprocess_data(
        config_path=args.config,
        save_outputs=not args.no_save
    )


if __name__ == "__main__":
    main()
