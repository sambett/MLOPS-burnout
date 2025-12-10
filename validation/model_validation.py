"""
Model validation with performance gates and quality checks.

This module validates trained models against performance thresholds
and provides deployment recommendations.
"""

import pandas as pd
import numpy as np
import logging
import sys
from pathlib import Path
from typing import Dict, Any, Tuple, Optional

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from src.config import Config, load_thresholds
from src.utils import (
    setup_logging,
    save_json,
    load_model,
    calculate_metrics,
    generate_classification_report_dict,
    get_confusion_matrix,
    ensure_directory
)
from src.exceptions import ModelValidationError

# ✅ FIX: Make Deepchecks mandatory - fail if not installed
try:
    from deepchecks.tabular import Dataset
    from deepchecks.tabular.suites import model_evaluation
    DEEPCHECKS_AVAILABLE = True
except ImportError:
    raise ImportError(
        "Deepchecks is required but not installed. "
        "Install it with: pip install deepchecks"
    )

logger = logging.getLogger(__name__)


class ModelValidator:
    """Validate model performance and quality."""

    def __init__(self, config_path: str = "config/config.yaml"):
        """
        Initialize model validator.

        Args:
            config_path: Path to configuration file
        """
        self.config = Config(config_path)
        self.thresholds = load_thresholds(self.config.get('validation.thresholds_path'))
        self.validation_results = {}

    def validate_performance_thresholds(
        self,
        metrics: Dict[str, float]
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        Validate metrics against minimum thresholds.

        Args:
            metrics: Dictionary of performance metrics

        Returns:
            Tuple of (passed, validation_report)
        """
        report = {
            "performance_validation": {},
            "passed": True,
            "errors": [],
            "warnings": []
        }

        min_requirements = self.thresholds['minimum_requirements']

        # Check each metric against threshold
        for metric_name, threshold in min_requirements.items():
            actual_value = metrics.get(metric_name)

            if actual_value is None:
                report["warnings"].append(f"Metric '{metric_name}' not found in results")
                continue

            # Check if metric meets threshold
            meets_threshold = actual_value >= threshold

            report["performance_validation"][metric_name] = {
                "threshold": threshold,
                "actual": actual_value,
                "passed": meets_threshold,
                "margin": actual_value - threshold
            }

            if not meets_threshold:
                report["errors"].append(
                    f"{metric_name.upper()} ({actual_value:.4f}) below threshold ({threshold:.4f})"
                )
                report["passed"] = False

        logger.info(f"Performance threshold validation {'PASSED' if report['passed'] else 'FAILED'}")
        return report["passed"], report

    def compare_with_production(
        self,
        metrics: Dict[str, float]
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        Compare new model with current production model.

        Args:
            metrics: New model metrics

        Returns:
            Tuple of (is_better, comparison_report)
        """
        report = {
            "production_comparison": {},
            "passed": True,
            "improvements": [],
            "degradations": []
        }

        production_metrics = self.thresholds['production_deployment']
        min_improvement = production_metrics.get('minimum_improvement', 0.01)

        # Compare ROC-AUC (primary metric)
        new_roc_auc = metrics.get('roc_auc', 0.0)
        prod_roc_auc = production_metrics.get('roc_auc', 0.0)

        improvement = new_roc_auc - prod_roc_auc
        is_better = improvement >= min_improvement

        report["production_comparison"]["roc_auc"] = {
            "production": prod_roc_auc,
            "new_model": new_roc_auc,
            "improvement": improvement,
            "meets_minimum_improvement": is_better,
            "required_improvement": min_improvement
        }

        # Compare other metrics
        for metric_name in ['f1_score', 'precision', 'recall', 'accuracy']:
            prod_value = production_metrics.get(metric_name, 0.0)
            new_value = metrics.get(metric_name, 0.0)
            diff = new_value - prod_value

            report["production_comparison"][metric_name] = {
                "production": prod_value,
                "new_model": new_value,
                "difference": diff
            }

            if diff > 0:
                report["improvements"].append(
                    f"{metric_name}: +{diff:.4f} ({prod_value:.4f} → {new_value:.4f})"
                )
            elif diff < -0.01:  # Degradation threshold
                report["degradations"].append(
                    f"{metric_name}: {diff:.4f} ({prod_value:.4f} → {new_value:.4f})"
                )

        # Overall recommendation
        if is_better:
            report["recommendation"] = "DEPLOY - Model shows significant improvement"
        elif improvement > 0:
            report["recommendation"] = "REVIEW - Model improved but below minimum threshold"
        else:
            report["recommendation"] = "DON'T DEPLOY - Model does not outperform production"
            report["passed"] = False

        logger.info(f"Production comparison: {report['recommendation']}")
        return is_better, report

    def validate_prediction_distribution(
        self,
        y_pred: np.ndarray,
        y_pred_proba: np.ndarray
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        Validate prediction distribution for anomalies.

        Args:
            y_pred: Predicted labels
            y_pred_proba: Predicted probabilities

        Returns:
            Tuple of (passed, distribution_report)
        """
        report = {
            "prediction_distribution": {},
            "passed": True,
            "warnings": []
        }

        # Check prediction class balance
        unique, counts = np.unique(y_pred, return_counts=True)
        class_distribution = dict(zip(unique, counts))
        class_percentages = {k: (v/len(y_pred)*100) for k, v in class_distribution.items()}

        report["prediction_distribution"]["class_counts"] = class_distribution
        report["prediction_distribution"]["class_percentages"] = class_percentages

        # Warning if predictions are too imbalanced
        if len(unique) == 1:
            report["warnings"].append("Model predicts only one class - possible issue")
            report["passed"] = False

        # Check probability distribution
        prob_positive = y_pred_proba[:, 1] if len(y_pred_proba.shape) > 1 else y_pred_proba

        # Check for extreme probabilities
        extreme_low = (prob_positive < 0.01).sum()
        extreme_high = (prob_positive > 0.99).sum()
        total_extreme = extreme_low + extreme_high

        if total_extreme / len(prob_positive) > 0.5:
            report["warnings"].append(
                f"High proportion of extreme probabilities: {total_extreme/len(prob_positive):.1%}"
            )

        report["prediction_distribution"]["probability_stats"] = {
            "mean": float(np.mean(prob_positive)),
            "std": float(np.std(prob_positive)),
            "min": float(np.min(prob_positive)),
            "max": float(np.max(prob_positive)),
            "extreme_predictions_pct": float(total_extreme / len(prob_positive) * 100)
        }

        logger.info("Prediction distribution validation completed")
        return report["passed"], report

    def run_deepchecks_model_evaluation(
        self,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        model: Any
    ) -> Tuple[bool, Any]:
        """
        Run Deepchecks model evaluation suite.

        Args:
            X_test: Test features
            y_test: Test labels
            model: Trained model

        Returns:
            Tuple of (passed, deepchecks_results)
        """
        if not DEEPCHECKS_AVAILABLE:
            logger.warning("Deepchecks not available, skipping model evaluation suite")
            return True, None

        # Create Deepchecks Dataset
        dataset = Dataset(
            pd.concat([X_test, y_test], axis=1),
            label=y_test.name,
            cat_features=[]
        )

        # Run model evaluation suite
        suite = model_evaluation()
        result = suite.run(dataset, model)

        # Check if all tests passed
        passed = result.passed()

        logger.info(f"Deepchecks model evaluation suite {'PASSED' if passed else 'FAILED'}")
        return passed, result

    def validate_model(
        self,
        model_path: str,
        X_test_path: str,
        y_test_path: str,
        save_report: bool = True
    ) -> bool:
        """
        Run complete model validation.

        Args:
            model_path: Path to trained model
            X_test_path: Path to test features
            y_test_path: Path to test labels
            save_report: Whether to save validation report

        Returns:
            True if model passes all validations
        """
        logger.info("="*80)
        logger.info("STARTING MODEL VALIDATION")
        logger.info("="*80)

        # Load model and test data
        logger.info(f"\nLoading model from {model_path}")
        model = load_model(model_path)

        logger.info(f"Loading test data...")
        X_test = pd.read_csv(X_test_path)
        y_test = pd.read_csv(y_test_path).squeeze()

        logger.info(f"Test set shape: {X_test.shape}")
        logger.info(f"Test labels shape: {y_test.shape}")

        # Make predictions
        logger.info("\nGenerating predictions...")
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)

        # Calculate metrics
        logger.info("\nCalculating performance metrics...")
        metrics = calculate_metrics(y_test, y_pred, y_pred_proba)

        logger.info("\nModel Performance:")
        for metric, value in metrics.items():
            logger.info(f"  {metric}: {value:.4f}")

        # Initialize results
        all_passed = True
        final_report = {
            "model_path": model_path,
            "validation_timestamp": pd.Timestamp.now().isoformat(),
            "test_set_size": len(X_test),
            "metrics": metrics,
            "validations": {}
        }

        # 1. Performance threshold validation
        logger.info("\n" + "="*80)
        logger.info("[Validation 1/4] Checking performance thresholds...")
        logger.info("="*80)
        perf_passed, perf_report = self.validate_performance_thresholds(metrics)
        final_report["validations"]["performance_thresholds"] = perf_report
        all_passed = all_passed and perf_passed

        # 2. Production comparison
        logger.info("\n" + "="*80)
        logger.info("[Validation 2/4] Comparing with production model...")
        logger.info("="*80)
        comp_passed, comp_report = self.compare_with_production(metrics)
        final_report["validations"]["production_comparison"] = comp_report
        all_passed = all_passed and comp_passed

        # 3. Prediction distribution
        logger.info("\n" + "="*80)
        logger.info("[Validation 3/4] Validating prediction distribution...")
        logger.info("="*80)
        dist_passed, dist_report = self.validate_prediction_distribution(y_pred, y_pred_proba)
        final_report["validations"]["prediction_distribution"] = dist_report
        all_passed = all_passed and dist_passed

        # 4. Deepchecks model evaluation
        if DEEPCHECKS_AVAILABLE:
            logger.info("\n" + "="*80)
            logger.info("[Validation 4/4] Running Deepchecks model evaluation...")
            logger.info("="*80)
            deepchecks_passed, deepchecks_result = self.run_deepchecks_model_evaluation(
                X_test, y_test, model
            )
            final_report["validations"]["deepchecks_passed"] = deepchecks_passed
            all_passed = all_passed and deepchecks_passed

            # Save Deepchecks HTML report
            if save_report and deepchecks_result:
                report_dir = ensure_directory(self.config.get('validation.report_output_dir'))
                html_path = report_dir / "model_validation_deepchecks.html"
                deepchecks_result.save_as_html(str(html_path))
                logger.info(f"Saved Deepchecks report to {html_path}")

        # Add classification report
        class_report = generate_classification_report_dict(y_test, y_pred, target_names=['No Turnover', 'Turnover'])
        final_report["classification_report"] = class_report

        # Add confusion matrix
        cm = get_confusion_matrix(y_test, y_pred)
        final_report["confusion_matrix"] = {
            "matrix": cm.tolist(),
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1])
        }

        # Final status
        final_report["overall_passed"] = all_passed
        final_report["status"] = "PASS" if all_passed else "FAIL"
        final_report["deployment_recommendation"] = comp_report.get("recommendation", "REVIEW")

        # Save JSON report
        if save_report:
            report_dir = ensure_directory(self.config.get('validation.report_output_dir'))
            json_path = report_dir / "model_validation_metrics.json"
            save_json(final_report, str(json_path))
            logger.info(f"\nSaved validation metrics to {json_path}")

        # Print summary
        logger.info("\n" + "="*80)
        logger.info("MODEL VALIDATION SUMMARY")
        logger.info("="*80)
        logger.info(f"Overall Status: {final_report['status']}")
        logger.info(f"Deployment Recommendation: {final_report['deployment_recommendation']}")
        logger.info("")
        logger.info("Validation Results:")
        logger.info(f"  ✓ Performance Thresholds: {'PASS' if perf_passed else 'FAIL'}")
        logger.info(f"  ✓ Production Comparison: {'PASS' if comp_passed else 'FAIL'}")
        logger.info(f"  ✓ Prediction Distribution: {'PASS' if dist_passed else 'FAIL'}")
        if DEEPCHECKS_AVAILABLE:
            logger.info(f"  ✓ Deepchecks Suite: {'PASS' if deepchecks_passed else 'FAIL'}")
        logger.info("")
        logger.info("Model Metrics:")
        logger.info(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")
        logger.info(f"  F1-Score:  {metrics['f1_score']:.4f}")
        logger.info(f"  Precision: {metrics['precision']:.4f}")
        logger.info(f"  Recall:    {metrics['recall']:.4f}")
        logger.info(f"  Accuracy:  {metrics['accuracy']:.4f}")
        logger.info("="*80)

        # ✅ FIX: Raise exception if validation failed
        if not all_passed:
            error_messages = []

            # Collect errors from performance threshold validation
            if not perf_passed:
                perf_errors = perf_report.get("errors", [])
                error_messages.extend(perf_errors)

            # Collect errors from production comparison
            if not comp_passed:
                error_messages.append(comp_report.get("recommendation", "Production comparison failed"))

            # Collect warnings from prediction distribution
            if not dist_passed:
                dist_warnings = dist_report.get("warnings", [])
                error_messages.extend(dist_warnings)

            # Add Deepchecks failure
            if DEEPCHECKS_AVAILABLE and not deepchecks_passed:
                error_messages.append("Deepchecks model evaluation suite failed")

            error_summary = f"Model validation failed with {len(error_messages)} issues:\n" + "\n".join(f"  - {err}" for err in error_messages[:10])
            raise ModelValidationError(error_summary)

        return all_passed


def main():
    """Main function for command-line execution."""
    import argparse

    parser = argparse.ArgumentParser(description="Validate trained model")
    parser.add_argument(
        "--model-path",
        type=str,
        default="models/best_model_final.pkl",
        help="Path to trained model"
    )
    parser.add_argument(
        "--X-test",
        type=str,
        default="data/processed/X_test.csv",
        help="Path to test features"
    )
    parser.add_argument(
        "--y-test",
        type=str,
        default="data/processed/y_test.csv",
        help="Path to test labels"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to configuration file"
    )

    args = parser.parse_args()

    # Setup logging
    setup_logging(level="INFO")

    # Run validation
    validator = ModelValidator(config_path=args.config)
    passed = validator.validate_model(
        model_path=args.model_path,
        X_test_path=args.X_test,
        y_test_path=args.y_test,
        save_report=True
    )

    # Exit with appropriate code
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
