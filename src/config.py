"""
Configuration management for the ML pipeline.

This module handles loading and accessing configuration from YAML files.
"""

import yaml
from pathlib import Path
from typing import Dict, Any, Optional
import os
import logging

logger = logging.getLogger(__name__)


class Config:
    """Configuration loader and manager."""

    def __init__(self, config_path: str = "config/config.yaml"):
        """
        Initialize configuration loader.

        Args:
            config_path: Path to the main configuration YAML file
        """
        self.config_path = Path(config_path)
        self._config = self._load_config()
        logger.info(f"Configuration loaded from {self.config_path}")

    def _load_config(self) -> Dict[str, Any]:
        """
        Load configuration from YAML file.

        Returns:
            Dictionary containing configuration

        Raises:
            FileNotFoundError: If config file doesn't exist
            yaml.YAMLError: If YAML parsing fails
        """
        if not self.config_path.exists():
            raise FileNotFoundError(f"Config file not found: {self.config_path}")

        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            return config
        except yaml.YAMLError as e:
            logger.error(f"Error parsing YAML configuration: {e}")
            raise

    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value by dot-notation key.

        Args:
            key: Dot-separated key path (e.g., 'data.raw_data_path')
            default: Default value if key not found

        Returns:
            Configuration value or default

        Example:
            >>> config = Config()
            >>> config.get('model.type')
            'lightgbm'
        """
        keys = key.split('.')
        value = self._config

        for k in keys:
            if isinstance(value, dict):
                value = value.get(k, default)
            else:
                return default

        return value

    @property
    def project_info(self) -> Dict[str, Any]:
        """Get project information."""
        return self._config.get('project', {})

    @property
    def data_paths(self) -> Dict[str, Any]:
        """Get data paths configuration."""
        return self._config.get('data', {})

    @property
    def preprocessing_config(self) -> Dict[str, Any]:
        """Get preprocessing configuration."""
        return self._config.get('preprocessing', {})

    @property
    def model_config(self) -> Dict[str, Any]:
        """Get model configuration."""
        return self._config.get('model', {})

    @property
    def training_config(self) -> Dict[str, Any]:
        """Get training configuration."""
        return self._config.get('training', {})

    @property
    def validation_config(self) -> Dict[str, Any]:
        """Get validation configuration."""
        return self._config.get('validation', {})

    @property
    def mlflow_config(self) -> Dict[str, Any]:
        """Get MLflow configuration."""
        return self._config.get('mlflow', {})

    @property
    def dvc_config(self) -> Dict[str, Any]:
        """Get DVC configuration."""
        return self._config.get('dvc', {})

    @property
    def logging_config(self) -> Dict[str, Any]:
        """Get logging configuration."""
        return self._config.get('logging', {})

    def to_dict(self) -> Dict[str, Any]:
        """Return full configuration as dictionary."""
        return self._config.copy()


def load_schema(schema_path: str = "config/data_schema.yaml") -> Dict[str, Any]:
    """
    Load data schema from YAML file.

    Args:
        schema_path: Path to data schema YAML file

    Returns:
        Dictionary containing data schema

    Raises:
        FileNotFoundError: If schema file doesn't exist
    """
    schema_path = Path(schema_path)

    if not schema_path.exists():
        raise FileNotFoundError(f"Schema file not found: {schema_path}")

    with open(schema_path, 'r', encoding='utf-8') as f:
        schema = yaml.safe_load(f)

    logger.info(f"Data schema loaded from {schema_path}")
    return schema


def load_thresholds(thresholds_path: str = "config/model_thresholds.yaml") -> Dict[str, Any]:
    """
    Load performance thresholds from YAML file.

    Args:
        thresholds_path: Path to model thresholds YAML file

    Returns:
        Dictionary containing performance thresholds

    Raises:
        FileNotFoundError: If thresholds file doesn't exist
    """
    thresholds_path = Path(thresholds_path)

    if not thresholds_path.exists():
        raise FileNotFoundError(f"Thresholds file not found: {thresholds_path}")

    with open(thresholds_path, 'r', encoding='utf-8') as f:
        thresholds = yaml.safe_load(f)

    logger.info(f"Performance thresholds loaded from {thresholds_path}")
    return thresholds


def get_config(config_path: Optional[str] = None) -> Config:
    """
    Get configuration instance.

    Args:
        config_path: Optional path to config file

    Returns:
        Config instance
    """
    if config_path is None:
        config_path = os.getenv('ML_CONFIG_PATH', 'config/config.yaml')

    return Config(config_path)


if __name__ == "__main__":
    # Example usage
    config = Config()
    print(f"Project: {config.project_info['name']}")
    print(f"Model type: {config.get('model.type')}")
    print(f"Raw data path: {config.get('data.raw_data_path')}")

    # Load schema and thresholds
    schema = load_schema()
    print(f"Expected features: {schema['raw_features']['expected_count']}")

    thresholds = load_thresholds()
    print(f"Minimum ROC-AUC: {thresholds['minimum_requirements']['roc_auc']}")
