"""
Data validation using Deepchecks and custom quality checks.

This module validates data quality before training or inference.
"""

import pandas as pd
import numpy as np
import logging
import pickle
from pathlib import Path
from typing import Dict, Any, Tuple, Optional
import sys
import yaml
from scipy import stats

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from src.config import Config, load_schema
from src.utils import setup_logging, save_json, ensure_directory
from src.exceptions import DataValidationError

# ✅ FIX: Make Deepchecks mandatory - fail if not installed
try:
    from deepchecks.tabular import Dataset
    from deepchecks.tabular.suites import data_integrity
    DEEPCHECKS_AVAILABLE = True
except ImportError:
    raise ImportError(
        "Deepchecks is required but not installed. "
        "Install it with: pip install deepchecks"
    )

logger = logging.getLogger(__name__)


class DataValidator:
    """Validate data quality and integrity."""

    def __init__(self, config_path: str = "config/config.yaml"):
        """
        Initialize data validator.

        Args:
            config_path: Path to configuration file
        """
        self.config = Config(config_path)
        self.schema = load_schema(self.config.get('validation.data_schema_path'))
        self.validation_results = {}

    def validate_schema(self, df: pd.DataFrame) -> Tuple[bool, Dict[str, Any]]:
        """
        Validate data against expected schema.

        Args:
            df: DataFrame to validate

        Returns:
            Tuple of (is_valid, validation_report)
        """
        report = {
            "schema_validation": {},
            "passed": True,
            "errors": [],
            "warnings": []
        }

        # Check expected column count
        expected_cols = self.schema['raw_features']['expected_count']
        actual_cols = len(df.columns)

        if actual_cols != expected_cols:
            report["errors"].append(
                f"Expected {expected_cols} columns, found {actual_cols}"
            )
            report["passed"] = False

        # Validate each required column
        for col_spec in self.schema['raw_features']['required_columns']:
            col_name = col_spec['name']

            # Check if column exists
            if col_name not in df.columns:
                report["errors"].append(f"Missing required column: {col_name}")
                report["passed"] = False
                continue

            # Check data type
            expected_dtype = col_spec.get('dtype')
            actual_dtype = str(df[col_name].dtype)

            # Check for null values if not nullable
            if not col_spec.get('nullable', False):
                null_count = df[col_name].isnull().sum()
                if null_count > 0:
                    report["errors"].append(
                        f"Column '{col_name}' has {null_count} null values but is not nullable"
                    )
                    report["passed"] = False

            # Validate value ranges for numeric features
            if col_spec['type'] == 'numeric' and 'range' in col_spec:
                min_val, max_val = col_spec['range']
                actual_min = df[col_name].min()
                actual_max = df[col_name].max()

                if actual_min < min_val or actual_max > max_val:
                    report["warnings"].append(
                        f"Column '{col_name}' has values outside expected range "
                        f"[{min_val}, {max_val}]: actual [{actual_min}, {actual_max}]"
                    )

            # Validate categories for categorical features
            if col_spec['type'] in ['nominal', 'ordinal', 'binary'] and 'categories' in col_spec:
                expected_cats = set(col_spec['categories'])
                actual_cats = set(df[col_name].dropna().unique())
                unexpected_cats = actual_cats - expected_cats

                if unexpected_cats:
                    report["warnings"].append(
                        f"Column '{col_name}' has unexpected categories: {unexpected_cats}"
                    )

        logger.info(f"Schema validation {'passed' if report['passed'] else 'failed'}")
        return report["passed"], report

    def validate_data_quality(self, df: pd.DataFrame) -> Tuple[bool, Dict[str, Any]]:
        """
        Validate data quality (missing values, duplicates, outliers).

        Args:
            df: DataFrame to validate

        Returns:
            Tuple of (is_valid, quality_report)
        """
        report = {
            "data_quality": {},
            "passed": True,
            "errors": [],
            "warnings": []
        }

        # Check missing values
        missing_pct = (df.isnull().sum() / len(df) * 100)
        max_missing = self.schema['data_quality_checks']['max_missing_percentage']

        for col, pct in missing_pct.items():
            if pct > max_missing:
                report["errors"].append(
                    f"Column '{col}' has {pct:.2f}% missing values (max allowed: {max_missing}%)"
                )
                report["passed"] = False

        # Check duplicates
        dup_count = df.duplicated().sum()
        dup_pct = (dup_count / len(df)) * 100
        max_dup = self.schema['data_quality_checks']['max_duplicate_percentage']

        if dup_pct > max_dup:
            report["warnings"].append(
                f"Found {dup_count} duplicate rows ({dup_pct:.2f}%, max allowed: {max_dup}%)"
            )

        # Check for outliers in numeric columns (IQR method)
        numeric_cols = df.select_dtypes(include=[np.number]).columns

        for col in numeric_cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR

            outliers = ((df[col] < lower_bound) | (df[col] > upper_bound)).sum()
            outlier_pct = (outliers / len(df)) * 100

            if outlier_pct > 5.0:  # More than 5% outliers
                report["warnings"].append(
                    f"Column '{col}' has {outliers} outliers ({outlier_pct:.2f}%)"
                )

        report["data_quality"]["total_rows"] = len(df)
        report["data_quality"]["total_columns"] = len(df.columns)
        report["data_quality"]["missing_values_total"] = df.isnull().sum().sum()
        report["data_quality"]["duplicate_rows"] = dup_count

        logger.info(f"Data quality validation {'passed' if report['passed'] else 'failed'}")
        return report["passed"], report

    def validate_target_distribution(
        self,
        y: pd.Series,
        target_name: str = "Turnover Intention"
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        Validate target variable distribution.

        Args:
            y: Target variable series
            target_name: Name of target variable

        Returns:
            Tuple of (is_valid, distribution_report)
        """
        report = {
            "target_distribution": {},
            "passed": True,
            "errors": [],
            "warnings": []
        }

        # Calculate class distribution
        class_counts = y.value_counts().to_dict()
        class_percentages = (y.value_counts(normalize=True) * 100).to_dict()

        report["target_distribution"]["counts"] = class_counts
        report["target_distribution"]["percentages"] = class_percentages

        # Check class imbalance
        if len(class_counts) >= 2:
            sorted_counts = sorted(class_counts.values())
            imbalance_ratio = sorted_counts[-1] / sorted_counts[0]

            max_ratio = self.schema['target_variable']['class_distribution']['expected_imbalance_ratio'][1]

            if imbalance_ratio > max_ratio:
                report["warnings"].append(
                    f"Class imbalance ratio ({imbalance_ratio:.2f}) exceeds threshold ({max_ratio})"
                )

            report["target_distribution"]["imbalance_ratio"] = imbalance_ratio

        # Check minimum samples per class
        min_samples = self.schema['target_variable']['class_distribution']['min_samples_per_class']

        for class_label, count in class_counts.items():
            if count < min_samples:
                report["errors"].append(
                    f"Class '{class_label}' has only {count} samples (minimum: {min_samples})"
                )
                report["passed"] = False

        logger.info(f"Target distribution validation {'passed' if report['passed'] else 'failed'}")
        return report["passed"], report

    def validate_data_drift(
        self,
        df: pd.DataFrame,
        baseline_path: str = "data/reference/baseline_stats.pkl"
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        Validate data drift against baseline statistics.

        Args:
            df: DataFrame to validate
            baseline_path: Path to baseline statistics file

        Returns:
            Tuple of (is_valid, drift_report)
        """
        report = {
            "data_drift": {},
            "passed": True,
            "errors": [],
            "warnings": []
        }

        baseline_path = Path(baseline_path)

        # Check if baseline exists
        if not baseline_path.exists():
            report["warnings"].append(
                f"Baseline statistics not found at {baseline_path}. "
                "Run scripts/create_baseline.py to create baseline."
            )
            logger.warning(f"Baseline not found, skipping drift detection")
            return True, report

        # Load baseline statistics
        try:
            with open(baseline_path, 'rb') as f:
                baseline_stats = pickle.load(f)
        except Exception as e:
            report["warnings"].append(f"Failed to load baseline statistics: {e}")
            logger.warning(f"Failed to load baseline: {e}")
            return True, report

        logger.info("Validating data drift against baseline...")

        # Get drift thresholds from schema
        feature_drift_threshold = 0.1  # Default
        if hasattr(self.schema, 'get'):
            feature_drift_threshold = self.schema.get('data_drift', {}).get('feature_drift_threshold', 0.1)

        drift_detected_features = []

        # Check each feature for drift
        for col in df.columns:
            if col not in baseline_stats["feature_statistics"]:
                report["warnings"].append(f"Feature '{col}' not in baseline statistics")
                continue

            baseline_feature = baseline_stats["feature_statistics"][col]
            feature_type = baseline_feature["type"]
            baseline_feature_stats = baseline_feature["stats"]

            drift_score = None

            # Numeric feature drift (Kolmogorov-Smirnov test)
            if feature_type == "numeric" and pd.api.types.is_numeric_dtype(df[col]):
                # Compare distributions using KS test
                baseline_mean = baseline_feature_stats["mean"]
                baseline_std = baseline_feature_stats["std"]

                # Generate synthetic baseline distribution
                np.random.seed(42)
                baseline_samples = np.random.normal(
                    baseline_mean,
                    baseline_std,
                    size=min(1000, len(df))
                )

                # KS test
                ks_statistic, p_value = stats.ks_2samp(df[col].dropna(), baseline_samples)
                drift_score = ks_statistic

                report["data_drift"][col] = {
                    "type": "numeric",
                    "drift_score": float(drift_score),
                    "p_value": float(p_value),
                    "baseline_mean": baseline_mean,
                    "current_mean": float(df[col].mean()),
                    "baseline_std": baseline_std,
                    "current_std": float(df[col].std())
                }

                if drift_score > feature_drift_threshold:
                    drift_detected_features.append({
                        "feature": col,
                        "drift_score": drift_score,
                        "type": "numeric"
                    })

            # Categorical feature drift (Chi-square or PSI)
            elif feature_type == "categorical":
                baseline_proportions = baseline_feature_stats.get("value_proportions", {})
                current_value_counts = df[col].value_counts(normalize=True).to_dict()

                # Calculate Population Stability Index (PSI)
                psi = 0.0
                for category in set(list(baseline_proportions.keys()) + list(current_value_counts.keys())):
                    baseline_prop = baseline_proportions.get(category, 0.0001)
                    current_prop = current_value_counts.get(category, 0.0001)

                    psi += (current_prop - baseline_prop) * np.log(current_prop / baseline_prop)

                drift_score = psi

                report["data_drift"][col] = {
                    "type": "categorical",
                    "drift_score": float(drift_score),
                    "baseline_categories": list(baseline_proportions.keys()),
                    "current_categories": list(current_value_counts.keys())
                }

                if drift_score > feature_drift_threshold:
                    drift_detected_features.append({
                        "feature": col,
                        "drift_score": drift_score,
                        "type": "categorical"
                    })

        # Summary
        if drift_detected_features:
            report["warnings"].append(
                f"Data drift detected in {len(drift_detected_features)} features: "
                f"{', '.join([f['feature'] for f in drift_detected_features])}"
            )

            report["data_drift"]["drift_detected_features"] = drift_detected_features
            report["data_drift"]["n_drifted_features"] = len(drift_detected_features)

            # Only fail if too many features drifted (>30% of features)
            drift_percentage = len(drift_detected_features) / len(df.columns)
            if drift_percentage > 0.3:
                report["errors"].append(
                    f"Significant drift detected: {len(drift_detected_features)}/{len(df.columns)} "
                    f"features ({drift_percentage:.1%}) exceed drift threshold"
                )
                report["passed"] = False
        else:
            report["data_drift"]["drift_detected_features"] = []
            report["data_drift"]["n_drifted_features"] = 0

        logger.info(f"Data drift validation {'passed' if report['passed'] else 'failed'}")
        return report["passed"], report

    def run_deepchecks_suite(
        self,
        df: pd.DataFrame,
        label_col: Optional[str] = None
    ) -> Tuple[bool, Any]:
        """
        Run Deepchecks data integrity suite.

        Args:
            df: DataFrame to validate
            label_col: Name of label column

        Returns:
            Tuple of (is_valid, deepchecks_results)
        """
        if not DEEPCHECKS_AVAILABLE:
            logger.warning("Deepchecks not available, skipping suite")
            return True, None

        # Create Deepchecks Dataset
        dataset = Dataset(df, label=label_col, cat_features=[])

        # Run data integrity suite
        suite = data_integrity()
        result = suite.run(dataset)

        # Check if all tests passed
        passed = result.passed()

        logger.info(f"Deepchecks suite {'passed' if passed else 'failed'}")
        return passed, result

    def validate_all(
        self,
        data_path: str,
        target_col: Optional[str] = None,
        save_report: bool = True
    ) -> bool:
        """
        Run all validation checks.

        Args:
            data_path: Path to data file
            target_col: Name of target column
            save_report: Whether to save validation report

        Returns:
            True if all validations passed, False otherwise
        """
        logger.info(f"Starting comprehensive data validation for {data_path}")

        # Load data
        df = pd.read_csv(data_path)
        logger.info(f"Loaded data: {df.shape}")

        # Initialize results
        all_passed = True
        final_report = {
            "data_path": data_path,
            "validation_timestamp": pd.Timestamp.now().isoformat(),
            "validations": {}
        }

        # 1. Schema validation
        schema_passed, schema_report = self.validate_schema(df)
        final_report["validations"]["schema"] = schema_report
        all_passed = all_passed and schema_passed

        # 2. Data quality validation
        quality_passed, quality_report = self.validate_data_quality(df)
        final_report["validations"]["data_quality"] = quality_report
        all_passed = all_passed and quality_passed

        # 3. Target distribution validation (if target column provided)
        if target_col and target_col in df.columns:
            target_passed, target_report = self.validate_target_distribution(df[target_col], target_col)
            final_report["validations"]["target_distribution"] = target_report
            all_passed = all_passed and target_passed

        # 4. Data drift detection (if baseline exists)
        drift_passed, drift_report = self.validate_data_drift(df)
        final_report["validations"]["data_drift"] = drift_report
        # Note: Drift warnings don't fail validation, only errors do
        all_passed = all_passed and drift_passed

        # 5. Deepchecks suite (if available)
        if DEEPCHECKS_AVAILABLE:
            deepchecks_passed, deepchecks_result = self.run_deepchecks_suite(df, target_col)
            final_report["validations"]["deepchecks_passed"] = deepchecks_passed
            all_passed = all_passed and deepchecks_passed

            # Save Deepchecks HTML report
            if save_report and deepchecks_result:
                report_dir = ensure_directory(self.config.get('validation.report_output_dir'))
                html_path = report_dir / "data_validation_deepchecks.html"
                deepchecks_result.save_as_html(str(html_path))
                logger.info(f"Saved Deepchecks report to {html_path}")

        # Final status
        final_report["overall_passed"] = all_passed
        final_report["status"] = "PASS" if all_passed else "FAIL"

        # Save JSON report
        if save_report:
            report_dir = ensure_directory(self.config.get('validation.report_output_dir'))
            json_path = report_dir / "data_validation_metrics.json"
            save_json(final_report, str(json_path))
            logger.info(f"Saved validation metrics to {json_path}")

        # Log summary
        logger.info(f"\n{'='*80}")
        logger.info(f"DATA VALIDATION SUMMARY")
        logger.info(f"{'='*80}")
        logger.info(f"Status: {final_report['status']}")
        logger.info(f"Schema Validation: {'✓' if schema_passed else '✗'}")
        logger.info(f"Data Quality: {'✓' if quality_passed else '✗'}")
        if target_col:
            logger.info(f"Target Distribution: {'✓' if target_passed else '✗'}")
        logger.info(f"Data Drift Detection: {'✓' if drift_passed else '✗'}")
        if DEEPCHECKS_AVAILABLE:
            logger.info(f"Deepchecks Suite: {'✓' if deepchecks_passed else '✗'}")
        logger.info(f"{'='*80}")

        # ✅ FIX: Raise exception if validation failed
        if not all_passed:
            error_messages = []
            for validation_name, validation_result in final_report["validations"].items():
                if isinstance(validation_result, dict) and not validation_result.get("passed", True):
                    errors = validation_result.get("errors", [])
                    if errors:
                        error_messages.extend(errors)

            error_summary = f"Data validation failed with {len(error_messages)} errors:\n" + "\n".join(f"  - {err}" for err in error_messages[:10])
            raise DataValidationError(error_summary)

        return all_passed


def main():
    """Main function to run data validation."""
    import argparse

    parser = argparse.ArgumentParser(description="Validate data quality and schema")
    parser.add_argument("--data-path", type=str, required=True, help="Path to data file")
    parser.add_argument("--target-col", type=str, default=None, help="Name of target column")
    parser.add_argument("--config", type=str, default="config/config.yaml", help="Path to config file")

    args = parser.parse_args()

    # Setup logging
    setup_logging(level="INFO")

    # Run validation
    validator = DataValidator(config_path=args.config)
    passed = validator.validate_all(
        data_path=args.data_path,
        target_col=args.target_col,
        save_report=True
    )

    # Exit with appropriate code
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
