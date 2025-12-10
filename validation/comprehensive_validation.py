"""
Comprehensive validation suite - orchestrates all validation checks.

This script runs all validation checks in sequence:
1. Data validation
2. Model validation
3. Generates comprehensive report
"""

import sys
import logging
from pathlib import Path
from typing import Dict, Any
from datetime import datetime

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from src.config import Config
from src.utils import setup_logging, save_json, ensure_directory
from validation.data_validation import DataValidator
from validation.model_validation import ModelValidator

logger = logging.getLogger(__name__)


class ComprehensiveValidator:
    """Run all validation checks and generate comprehensive report."""

    def __init__(self, config_path: str = "config/config.yaml"):
        """
        Initialize comprehensive validator.

        Args:
            config_path: Path to configuration file
        """
        self.config = Config(config_path)
        self.results = {
            "validation_suite": "comprehensive",
            "timestamp": datetime.now().isoformat(),
            "validations": {},
            "overall_status": "PENDING"
        }

    def run_data_validation(
        self,
        data_path: str,
        target_col: str = "Turnover Intention"
    ) -> bool:
        """
        Run data validation checks.

        Args:
            data_path: Path to data file
            target_col: Name of target column

        Returns:
            True if validation passed
        """
        logger.info("\n" + "="*80)
        logger.info("STEP 1: DATA VALIDATION")
        logger.info("="*80)

        validator = DataValidator(config_path=str(self.config.config_path))
        passed = validator.validate_all(
            data_path=data_path,
            target_col=target_col,
            save_report=True
        )

        self.results["validations"]["data_validation"] = {
            "status": "PASS" if passed else "FAIL",
            "passed": passed
        }

        return passed

    def run_model_validation(
        self,
        model_path: str,
        X_test_path: str,
        y_test_path: str
    ) -> bool:
        """
        Run model validation checks.

        Args:
            model_path: Path to trained model
            X_test_path: Path to test features
            y_test_path: Path to test labels

        Returns:
            True if validation passed
        """
        logger.info("\n" + "="*80)
        logger.info("STEP 2: MODEL VALIDATION")
        logger.info("="*80)

        validator = ModelValidator(config_path=str(self.config.config_path))
        passed = validator.validate_model(
            model_path=model_path,
            X_test_path=X_test_path,
            y_test_path=y_test_path,
            save_report=True
        )

        self.results["validations"]["model_validation"] = {
            "status": "PASS" if passed else "FAIL",
            "passed": passed
        }

        return passed

    def generate_comprehensive_report(self) -> None:
        """Generate comprehensive validation report."""
        logger.info("\n" + "="*80)
        logger.info("GENERATING COMPREHENSIVE REPORT")
        logger.info("="*80)

        # Determine overall status
        all_passed = all(
            v.get("passed", False)
            for v in self.results["validations"].values()
        )

        self.results["overall_status"] = "PASS" if all_passed else "FAIL"
        self.results["overall_passed"] = all_passed

        # Count validations
        total_validations = len(self.results["validations"])
        passed_validations = sum(
            1 for v in self.results["validations"].values()
            if v.get("passed", False)
        )

        self.results["summary"] = {
            "total_validations": total_validations,
            "passed": passed_validations,
            "failed": total_validations - passed_validations,
            "success_rate": f"{(passed_validations/total_validations*100):.1f}%"
        }

        # Save comprehensive report
        report_dir = ensure_directory(self.config.get('validation.report_output_dir'))
        report_path = report_dir / "comprehensive_validation_report.json"
        save_json(self.results, str(report_path))

        logger.info(f"Saved comprehensive report to {report_path}")

    def run_all(
        self,
        data_path: str = None,
        model_path: str = None,
        X_test_path: str = None,
        y_test_path: str = None,
        target_col: str = "Turnover Intention"
    ) -> bool:
        """
        Run all validation checks.

        Args:
            data_path: Path to data file (uses config if not provided)
            model_path: Path to model (uses config if not provided)
            X_test_path: Path to test features (uses config if not provided)
            y_test_path: Path to test labels (uses config if not provided)
            target_col: Name of target column

        Returns:
            True if all validations passed
        """
        logger.info("\n" + "="*80)
        logger.info("COMPREHENSIVE VALIDATION SUITE")
        logger.info("="*80)
        logger.info(f"Started at: {self.results['timestamp']}")

        # Use config defaults if paths not provided
        if data_path is None:
            data_path = self.config.get('data.raw_data_path')
        if model_path is None:
            model_path = self.config.get('model.artifact_path')
        if X_test_path is None:
            X_test_path = self.config.get('data.processed_data.X_test')
        if y_test_path is None:
            y_test_path = self.config.get('data.processed_data.y_test')

        # Track overall success
        all_passed = True

        # 1. Data Validation
        try:
            data_passed = self.run_data_validation(data_path, target_col)
            all_passed = all_passed and data_passed
        except Exception as e:
            logger.error(f"Data validation failed with error: {e}")
            self.results["validations"]["data_validation"] = {
                "status": "ERROR",
                "passed": False,
                "error": str(e)
            }
            all_passed = False

        # 2. Model Validation
        try:
            model_passed = self.run_model_validation(model_path, X_test_path, y_test_path)
            all_passed = all_passed and model_passed
        except Exception as e:
            logger.error(f"Model validation failed with error: {e}")
            self.results["validations"]["model_validation"] = {
                "status": "ERROR",
                "passed": False,
                "error": str(e)
            }
            all_passed = False

        # 3. Generate comprehensive report
        self.generate_comprehensive_report()

        # Print final summary
        logger.info("\n" + "="*80)
        logger.info("COMPREHENSIVE VALIDATION SUMMARY")
        logger.info("="*80)
        logger.info(f"Overall Status: {self.results['overall_status']}")
        logger.info(f"Success Rate: {self.results['summary']['success_rate']}")
        logger.info("")
        logger.info("Validation Results:")

        for val_name, val_result in self.results["validations"].items():
            status_icon = "✓" if val_result["passed"] else "✗"
            logger.info(f"  {status_icon} {val_name}: {val_result['status']}")

        logger.info("="*80)
        logger.info(f"Detailed reports saved to: {self.config.get('validation.report_output_dir')}")
        logger.info("="*80)

        return all_passed


def main():
    """Main function for command-line execution."""
    import argparse

    parser = argparse.ArgumentParser(description="Run comprehensive validation suite")
    parser.add_argument(
        "--data-path",
        type=str,
        default=None,
        help="Path to data file (uses config default if not provided)"
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Path to model file (uses config default if not provided)"
    )
    parser.add_argument(
        "--X-test",
        type=str,
        default=None,
        help="Path to test features (uses config default if not provided)"
    )
    parser.add_argument(
        "--y-test",
        type=str,
        default=None,
        help="Path to test labels (uses config default if not provided)"
    )
    parser.add_argument(
        "--target-col",
        type=str,
        default="Turnover Intention",
        help="Name of target column"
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

    # Run comprehensive validation
    validator = ComprehensiveValidator(config_path=args.config)
    passed = validator.run_all(
        data_path=args.data_path,
        model_path=args.model_path,
        X_test_path=args.X_test,
        y_test_path=args.y_test,
        target_col=args.target_col
    )

    # Exit with appropriate code
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
