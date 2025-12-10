"""
Model training pipeline with MLflow integration.

This module handles training ML models with experiment tracking and model registry.
"""

import pandas as pd
import numpy as np
import logging
import time
from pathlib import Path
from typing import Dict, Any, Tuple, Optional
from datetime import datetime

from sklearn.model_selection import RandomizedSearchCV, cross_val_score
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from scipy.stats import randint, uniform

from src.config import Config
from src.utils import (
    setup_logging,
    load_data,
    load_model,
    save_model,
    save_json,
    calculate_metrics,
    ensure_directory
)

logger = logging.getLogger(__name__)

# MLflow imports - fail if not available
try:
    import mlflow
    import mlflow.sklearn
    import mlflow.lightgbm
    import mlflow.xgboost
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False
    logger.warning("MLflow not available - experiment tracking disabled")


class ModelTrainer:
    """Train and evaluate ML models with MLflow tracking."""

    def __init__(self, config_path: str = "config/config.yaml"):
        """
        Initialize model trainer.

        Args:
            config_path: Path to configuration file
        """
        self.config = Config(config_path)
        self.mlflow_enabled = MLFLOW_AVAILABLE and self.config.get('mlflow.tracking_uri') is not None

        if self.mlflow_enabled:
            self._setup_mlflow()

    def _setup_mlflow(self) -> None:
        """Setup MLflow tracking."""
        tracking_uri = self.config.get('mlflow.tracking_uri')
        experiment_name = self.config.get('mlflow.experiment_name')

        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)

        logger.info(f"MLflow tracking configured: {tracking_uri}")
        logger.info(f"Experiment: {experiment_name}")

    def load_training_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Load preprocessed training and test data.

        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        paths = self.config.get('data.processed_data')

        X_train = load_data(paths['X_train'])
        X_test = load_data(paths['X_test'])
        y_train = pd.read_csv(paths['y_train']).squeeze()
        y_test = pd.read_csv(paths['y_test']).squeeze()

        logger.info(f"Loaded training data: {X_train.shape}, {y_train.shape}")
        logger.info(f"Loaded test data: {X_test.shape}, {y_test.shape}")

        # Calculate class imbalance ratio for scale_pos_weight
        class_counts = y_train.value_counts()
        scale_pos_weight = class_counts[0] / class_counts[1] if len(class_counts) == 2 else 1.0
        logger.info(f"Class distribution: {class_counts.to_dict()}")
        logger.info(f"Scale pos weight: {scale_pos_weight:.4f}")

        self.scale_pos_weight = scale_pos_weight

        return X_train, X_test, y_train, y_test

    def get_baseline_models(self) -> Dict[str, Any]:
        """
        Get baseline models configuration.

        Returns:
            Dictionary of model name to model instance
        """
        models = {
            'Logistic Regression': LogisticRegression(
                max_iter=1000,
                random_state=42,
                class_weight='balanced'
            ),
            'Random Forest': RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                class_weight='balanced',
                n_jobs=-1
            ),
            'XGBoost': XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                scale_pos_weight=self.scale_pos_weight,
                random_state=42,
                n_jobs=-1,
                eval_metric='logloss'
            ),
            'LightGBM': LGBMClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                class_weight='balanced',
                random_state=42,
                n_jobs=-1,
                verbose=-1
            ),
            'Neural Network': MLPClassifier(
                hidden_layer_sizes=(100, 50),
                max_iter=500,
                random_state=42,
                early_stopping=True
            )
        }

        return models

    def train_baseline_models(
        self,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        y_train: pd.Series,
        y_test: pd.Series
    ) -> Dict[str, Dict[str, Any]]:
        """
        Train baseline models.

        Args:
            X_train: Training features
            X_test: Test features
            y_train: Training labels
            y_test: Test labels

        Returns:
            Dictionary of results for each model
        """
        logger.info("\n" + "="*80)
        logger.info("TRAINING BASELINE MODELS")
        logger.info("="*80)

        models = self.get_baseline_models()
        results = {}

        for model_name, model in models.items():
            logger.info(f"\nTraining {model_name}...")

            # Start MLflow run
            if self.mlflow_enabled:
                run_name = f"baseline_{model_name.lower().replace(' ', '_')}"
                mlflow.start_run(run_name=run_name)
                mlflow.log_param("model_type", "baseline")
                mlflow.log_param("model_name", model_name)

            try:
                # Train
                start_time = time.time()
                model.fit(X_train, y_train)
                training_time = time.time() - start_time

                # Predict
                y_pred = model.predict(X_test)
                y_pred_proba = model.predict_proba(X_test)

                # Calculate metrics
                metrics = calculate_metrics(y_test, y_pred, y_pred_proba)
                metrics['training_time'] = training_time

                # Log to MLflow
                if self.mlflow_enabled:
                    mlflow.log_metrics(metrics)
                    mlflow.sklearn.log_model(model, "model")

                # Store results
                results[model_name] = {
                    'model': model,
                    'metrics': metrics,
                    'predictions': y_pred,
                    'probabilities': y_pred_proba
                }

                logger.info(f"  ROC-AUC: {metrics['roc_auc']:.4f}")
                logger.info(f"  F1-Score: {metrics['f1_score']:.4f}")
                logger.info(f"  Training time: {training_time:.2f}s")

            except Exception as e:
                logger.error(f"Failed to train {model_name}: {e}")
                raise
            finally:
                if self.mlflow_enabled:
                    mlflow.end_run()

        return results

    def get_hyperparameter_distributions(self, model_name: str) -> Dict[str, Any]:
        """
        Get hyperparameter distributions for tuning.

        Args:
            model_name: Name of model

        Returns:
            Dictionary of parameter distributions
        """
        distributions = {
            'Random Forest': {
                'n_estimators': [100, 200, 300, 400, 500],
                'max_depth': [5, 10, 15, 20, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4],
                'max_features': ['sqrt', 'log2']
            },
            'XGBoost': {
                'n_estimators': [100, 200, 300, 400, 500],
                'max_depth': [3, 5, 7, 9],
                'learning_rate': [0.01, 0.05, 0.1, 0.2, 0.3],
                'subsample': [0.6, 0.7, 0.8, 0.9, 1.0],
                'colsample_bytree': [0.6, 0.7, 0.8, 0.9, 1.0],
                'gamma': [0, 0.1, 0.2, 0.5]
            },
            'LightGBM': {
                'n_estimators': [100, 200, 300, 400, 500],
                'max_depth': [3, 5, 7, 9, -1],
                'learning_rate': [0.01, 0.05, 0.1, 0.2, 0.3],
                'num_leaves': [15, 31, 63, 127],
                'min_child_samples': [10, 20, 30, 50],
                'subsample': [0.6, 0.7, 0.8, 0.9, 1.0],
                'colsample_bytree': [0.6, 0.7, 0.8, 0.9, 1.0]
            },
            'Neural Network': {
                'hidden_layer_sizes': [(50,), (100,), (100, 50), (100, 100), (150, 100, 50)],
                'activation': ['relu', 'tanh'],
                'alpha': [0.0001, 0.001, 0.01],
                'learning_rate': ['constant', 'adaptive']
            }
        }

        return distributions.get(model_name, {})

    def fine_tune_model(
        self,
        model_name: str,
        base_model: Any,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        y_train: pd.Series,
        y_test: pd.Series,
        n_iter: int = 50,
        cv: int = 5
    ) -> Dict[str, Any]:
        """
        Fine-tune model using RandomizedSearchCV.

        Args:
            model_name: Name of model
            base_model: Base model instance
            X_train: Training features
            X_test: Test features
            y_train: Training labels
            y_test: Test labels
            n_iter: Number of parameter settings sampled
            cv: Number of cross-validation folds

        Returns:
            Dictionary with tuned model and results
        """
        logger.info(f"\nFine-tuning {model_name}...")

        param_distributions = self.get_hyperparameter_distributions(model_name)

        if not param_distributions:
            logger.warning(f"No hyperparameter distributions for {model_name}, skipping tuning")
            return None

        # Start MLflow run
        if self.mlflow_enabled:
            run_name = f"tuned_{model_name.lower().replace(' ', '_')}"
            mlflow.start_run(run_name=run_name)
            mlflow.log_param("model_type", "fine_tuned")
            mlflow.log_param("model_name", model_name)
            mlflow.log_param("n_iter", n_iter)
            mlflow.log_param("cv_folds", cv)

        try:
            # RandomizedSearchCV
            random_search = RandomizedSearchCV(
                estimator=base_model,
                param_distributions=param_distributions,
                n_iter=n_iter,
                cv=cv,
                scoring='roc_auc',
                n_jobs=-1,
                random_state=42,
                verbose=1
            )

            start_time = time.time()
            random_search.fit(X_train, y_train)
            training_time = time.time() - start_time

            # Get best model
            best_model = random_search.best_estimator_

            # Predict
            y_pred = best_model.predict(X_test)
            y_pred_proba = best_model.predict_proba(X_test)

            # Calculate metrics
            metrics = calculate_metrics(y_test, y_pred, y_pred_proba)
            metrics['training_time'] = training_time
            metrics['cv_best_score'] = random_search.best_score_

            # Log to MLflow
            if self.mlflow_enabled:
                mlflow.log_params(random_search.best_params_)
                mlflow.log_metrics(metrics)

                # Log model with appropriate logger
                if 'LightGBM' in model_name:
                    mlflow.lightgbm.log_model(best_model, "model")
                elif 'XGBoost' in model_name:
                    mlflow.xgboost.log_model(best_model, "model")
                else:
                    mlflow.sklearn.log_model(best_model, "model")

            logger.info(f"  Best CV Score: {random_search.best_score_:.4f}")
            logger.info(f"  Test ROC-AUC: {metrics['roc_auc']:.4f}")
            logger.info(f"  Best params: {random_search.best_params_}")

            return {
                'model': best_model,
                'metrics': metrics,
                'best_params': random_search.best_params_,
                'predictions': y_pred,
                'probabilities': y_pred_proba
            }

        except Exception as e:
            logger.error(f"Failed to tune {model_name}: {e}")
            raise
        finally:
            if self.mlflow_enabled:
                mlflow.end_run()

    def select_best_model(
        self,
        baseline_results: Dict[str, Dict],
        tuned_results: Dict[str, Dict]
    ) -> Tuple[str, Any, Dict]:
        """
        Select best model based on ROC-AUC.

        Args:
            baseline_results: Results from baseline models
            tuned_results: Results from tuned models

        Returns:
            Tuple of (model_name, model, metrics)
        """
        all_results = {}

        # Add baseline results
        for name, result in baseline_results.items():
            all_results[f"{name} (Baseline)"] = result

        # Add tuned results
        for name, result in tuned_results.items():
            if result:
                all_results[f"{name} (Tuned)"] = result

        # Find best by ROC-AUC
        best_name = max(all_results.keys(), key=lambda x: all_results[x]['metrics']['roc_auc'])
        best_result = all_results[best_name]

        logger.info("\n" + "="*80)
        logger.info("BEST MODEL SELECTION")
        logger.info("="*80)
        logger.info(f"Best model: {best_name}")
        logger.info(f"ROC-AUC: {best_result['metrics']['roc_auc']:.4f}")
        logger.info(f"F1-Score: {best_result['metrics']['f1_score']:.4f}")
        logger.info("="*80)

        return best_name, best_result['model'], best_result['metrics']

    def save_best_model(
        self,
        model_name: str,
        model: Any,
        metrics: Dict[str, float],
        best_params: Optional[Dict] = None
    ) -> None:
        """
        Save best model and metadata.

        Args:
            model_name: Name of best model
            model: Best model instance
            metrics: Performance metrics
            best_params: Best hyperparameters (if tuned)
        """
        # Save model
        model_path = self.config.get('model.artifact_path')
        save_model(model, model_path)

        # Create metadata
        metadata = {
            "model_metadata": {
                "model_name": model_name,
                "training_date": datetime.now().isoformat(),
                "framework": "lightgbm" if "LightGBM" in model_name else "sklearn"
            },
            "performance_metrics": {
                "test_set": metrics
            },
            "hyperparameters": best_params or {},
            "preprocessing_pipeline": self.config.get('preprocessing.pipeline_path'),
            "versioning": {
                "model_version": "1.0",
                "last_updated": datetime.now().strftime('%Y-%m-%d')
            }
        }

        # Save metadata as JSON
        metadata_path = self.config.get('model.metadata_path')
        save_json(metadata, metadata_path)

        logger.info(f"Saved best model to {model_path}")
        logger.info(f"Saved metadata to {metadata_path}")


def train_model(
    config_path: str = "config/config.yaml",
    tune_models: bool = True,
    n_iter: int = 50,
    cv: int = 5
) -> Tuple[Any, Dict[str, float]]:
    """
    Complete training pipeline.

    Args:
        config_path: Path to configuration file
        tune_models: Whether to fine-tune models
        n_iter: Number of iterations for tuning
        cv: Number of CV folds

    Returns:
        Tuple of (best_model, best_metrics)
    """
    logger.info("\n" + "="*80)
    logger.info("STARTING MODEL TRAINING PIPELINE")
    logger.info("="*80)

    # Initialize trainer
    trainer = ModelTrainer(config_path)

    # Load data
    X_train, X_test, y_train, y_test = trainer.load_training_data()

    # Train baseline models
    baseline_results = trainer.train_baseline_models(X_train, X_test, y_train, y_test)

    # Fine-tune models
    tuned_results = {}
    if tune_models:
        logger.info("\n" + "="*80)
        logger.info("FINE-TUNING MODELS")
        logger.info("="*80)

        # Only tune tree-based models (faster)
        models_to_tune = ['Random Forest', 'XGBoost', 'LightGBM', 'Neural Network']

        for model_name in models_to_tune:
            if model_name in baseline_results:
                base_model = trainer.get_baseline_models()[model_name]
                result = trainer.fine_tune_model(
                    model_name, base_model,
                    X_train, X_test, y_train, y_test,
                    n_iter=n_iter, cv=cv
                )
                if result:
                    tuned_results[model_name] = result

    # Select best model
    best_name, best_model, best_metrics = trainer.select_best_model(baseline_results, tuned_results)

    # Save best model
    best_params = None
    if best_name in tuned_results:
        best_params = tuned_results[best_name.replace(" (Tuned)", "")].get('best_params')

    trainer.save_best_model(best_name, best_model, best_metrics, best_params)

    logger.info("\n" + "="*80)
    logger.info("TRAINING PIPELINE COMPLETED")
    logger.info("="*80)

    return best_model, best_metrics


def main():
    """Main function for command-line execution."""
    import argparse

    parser = argparse.ArgumentParser(description="Train mental health turnover prediction models")
    parser.add_argument("--config", type=str, default="config/config.yaml", help="Path to config file")
    parser.add_argument("--no-tune", action="store_true", help="Skip hyperparameter tuning")
    parser.add_argument("--n-iter", type=int, default=50, help="Number of tuning iterations")
    parser.add_argument("--cv", type=int, default=5, help="Number of CV folds")

    args = parser.parse_args()

    # Setup logging
    setup_logging(level="INFO")

    # Train model
    model, metrics = train_model(
        config_path=args.config,
        tune_models=not args.no_tune,
        n_iter=args.n_iter,
        cv=args.cv
    )

    logger.info("\nTraining complete!")
    logger.info(f"Best model metrics: {metrics}")


if __name__ == "__main__":
    main()
