# Mental Health Turnover Prediction - MLOps Pipeline

Production-ready ML pipeline for predicting employee turnover intention based on mental health and workplace factors.

## 📊 Project Overview

This project implements an end-to-end MLOps pipeline for predicting healthcare employee turnover using machine learning. The pipeline includes:

- ✅ Production Python code (no notebooks in production)
- ✅ Comprehensive data validation with Deepchecks
- ✅ Model performance validation gates
- ✅ DVC for data and model versioning
- ✅ MLflow for experiment tracking
- ✅ CI/CD pipeline configuration
- ✅ Automated testing suite

### Model Performance

| Metric | Value |
|--------|-------|
| **Model** | LightGBM (Tuned) |
| **ROC-AUC** | 0.7463 |
| **F1-Score** | 0.8266 |
| **Precision** | 0.8060 |
| **Recall** | 0.8483 |
| **Accuracy** | 0.7625 |

---

## 🏗️ Project Structure

```
mlops2/
├── config/                         # Configuration files
│   ├── config.yaml                 # Main configuration
│   ├── data_schema.yaml            # Data validation schema
│   └── model_thresholds.yaml       # Performance thresholds
│
├── data/                           # Data storage (DVC tracked)
│   ├── raw/                        # Raw datasets
│   ├── processed/                  # Processed datasets
│   └── reference/                  # Baseline data for drift detection
│
├── models/                         # Model artifacts (DVC tracked)
│   ├── best_model_final.pkl        # Trained LightGBM model
│   ├── preprocessing_pipeline.pkl  # Preprocessing pipeline
│   └── metadata.json               # Model metadata
│
├── src/                            # Production source code
│   ├── config.py                   # Configuration loader
│   ├── preprocessing.py            # Data preprocessing functions
│   ├── train.py                    # Training pipeline
│   ├── predict.py                  # Inference pipeline
│   └── utils.py                    # Helper utilities
│
├── validation/                     # Validation scripts
│   ├── data_validation.py          # Data quality checks
│   ├── model_validation.py         # Model performance validation
│   ├── comprehensive_validation.py # Full validation suite
│   └── monitoring.py               # Production monitoring
│
├── tests/                          # Unit and integration tests
│   ├── test_preprocessing.py
│   ├── test_model.py
│   ├── test_predict.py
│   └── test_validation.py
│
├── reports/                        # Generated reports
│   ├── validation_reports/
│   └── model_performance/
│
├── scripts/                        # Utility scripts
│   ├── setup_dvc.sh
│   ├── setup_mlflow.sh
│   └── convert_metadata.py
│
├── requirements.txt                # Production dependencies
├── requirements-dev.txt            # Development dependencies
├── .gitignore                      # Git ignore patterns
├── .dvcignore                      # DVC ignore patterns
├── dvc.yaml                        # DVC pipeline definition
└── params.yaml                     # DVC parameters
```

---

## 🚀 Quick Start

### 1. Installation

```bash
# Clone the repository
git clone <repository-url>
cd mlops2

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
pip install -r requirements-dev.txt  # For development
```

### 2. Setup DVC (Data Version Control)

```bash
# Initialize DVC (if not already done)
dvc init

# Configure remote storage (example with local storage)
dvc remote add -d storage ../dvc-storage

# Pull data and models
dvc pull
```

### 3. Setup MLflow (Experiment Tracking)

```bash
# Start MLflow server
mlflow server --host 0.0.0.0 --port 5000

# Access MLflow UI at http://localhost:5000
```

---

## 📖 Usage

### Making Predictions (Inference)

```python
from src.predict import TurnoverPredictor

# Load predictor
predictor = TurnoverPredictor()

# Single employee prediction
employee_data = {
    "Stress Level": 8,
    "Job Satisfaction": 2,
    "Mental Health Absences": 10,
    "Burnout Frequency": "Often",
    "Employee Type": "Registered Nurse",
    "Department": "ICU",
    "Workplace Factor": "Heavy Workload",
    "Access to EAPs": "No"
}

result = predictor.predict_single(employee_data)
print(f"Turnover Risk: {result['turnover_risk_score']:.2%}")
print(f"Risk Level: {result['risk_level']}")
```

### Batch Predictions

```python
import pandas as pd
from src.predict import TurnoverPredictor

# Load data
employees_df = pd.read_csv("new_employees.csv")

# Load predictor and make predictions
predictor = TurnoverPredictor()
results = predictor.predict_batch(
    data=employees_df,
    output_path="predictions.csv"
)

print(results.head())
```

### Running Data Validation

```bash
# Validate raw data
python validation/data_validation.py \
    --data-path data/raw/Healthcare\ Workforce\ Mental\ Health\ Dataset.csv \
    --target-col "Turnover Intention"

# Validation report saved to:
# - reports/validation_reports/data_validation_metrics.json
# - reports/validation_reports/data_validation_deepchecks.html
```

### Training a New Model

```python
from src.train import train_model

# Train with default configuration
model, metrics = train_model(
    config_path="config/config.yaml",
    track_with_mlflow=True
)

print(f"Model ROC-AUC: {metrics['roc_auc']:.4f}")
```

---

## 🔍 Data Validation Gates

The pipeline includes multiple validation gates to ensure data and model quality:

### Gate 1: Data Quality Validation
- Schema validation (expected columns, types, ranges)
- Missing value checks
- Duplicate detection
- Outlier analysis
- Class balance verification

### Gate 2: Train-Test Validation
- Data leakage prevention
- Distribution similarity checks
- Stratification verification

### Gate 3: Model Performance Validation
- Minimum performance thresholds
- Comparison with production model
- Prediction distribution analysis
- Fairness and bias detection

### Gate 4: Production Monitoring
- Feature drift detection
- Prediction drift monitoring
- Performance degradation alerts

---

## 🧪 Running Tests

```bash
# Run all tests
pytest tests/

# Run with coverage
pytest tests/ --cov=src --cov=validation --cov-report=html

# Run specific test file
pytest tests/test_predict.py -v
```

---

## 🔄 DVC Workflow

### Tracking New Data

```bash
# Add data file to DVC
dvc add data/processed/X_train.csv

# Commit .dvc file to Git
git add data/processed/X_train.csv.dvc
git commit -m "Update training data"

# Push data to remote storage
dvc push
```

### Pulling Data on Another Machine

```bash
# Pull latest code
git pull

# Pull data and models
dvc pull
```

### Running the Full Pipeline

```bash
# Run all pipeline stages
dvc repro

# Compare experiments
dvc params diff
dvc metrics diff
```

---

## 📊 MLflow Experiment Tracking

### Viewing Experiments

```bash
# Start MLflow UI
mlflow ui --port 5000

# Open browser to http://localhost:5000
```

### Logging Custom Metrics

```python
import mlflow

with mlflow.start_run(run_name="experiment_1"):
    # Log parameters
    mlflow.log_params({
        "learning_rate": 0.01,
        "n_estimators": 200
    })

    # Train model
    # ...

    # Log metrics
    mlflow.log_metrics({
        "roc_auc": 0.75,
        "f1_score": 0.82
    })

    # Log model
    mlflow.sklearn.log_model(model, "model")
```

---

## ⚙️ Configuration

All configuration is managed through YAML files in the `config/` directory:

### config/config.yaml
Main configuration file containing:
- Data paths
- Model hyperparameters
- Training configuration
- Validation settings
- MLflow settings
- DVC settings

### config/data_schema.yaml
Data validation schema defining:
- Expected features and types
- Value ranges for numeric features
- Valid categories for categorical features
- Data quality thresholds

### config/model_thresholds.yaml
Performance thresholds for:
- Minimum acceptable metrics
- Production deployment criteria
- Performance monitoring alerts
- Data drift thresholds

---

## 🚨 Monitoring & Alerts

### Performance Monitoring

The pipeline monitors:
- Model performance metrics (ROC-AUC, F1, Precision, Recall)
- Feature drift (distributional changes in input features)
- Prediction drift (changes in prediction distribution)
- Data quality issues

### Alert Thresholds

Alerts are triggered when:
- Performance drops below thresholds (configurable in `model_thresholds.yaml`)
- Feature drift exceeds 10%
- Label drift exceeds 15%
- Data quality checks fail

---

## 🔧 Troubleshooting

### Common Issues

**Issue: DVC remote not configured**
```bash
# Configure local remote
dvc remote add -d storage /path/to/storage

# Or configure S3 remote
dvc remote add -d storage s3://bucket-name/path
```

**Issue: MLflow tracking URI not set**
```bash
# Set environment variable
export MLFLOW_TRACKING_URI=http://localhost:5000

# Or configure in config/config.yaml
```

**Issue: Missing dependencies**
```bash
# Reinstall all dependencies
pip install -r requirements.txt --force-reinstall
```

**Issue: Validation failures**
```bash
# Check validation reports
cat reports/validation_reports/data_validation_metrics.json

# Review detailed HTML report
open reports/validation_reports/data_validation_deepchecks.html
```

---

## 📚 Additional Resources

- [DVC Documentation](https://dvc.org/doc)
- [MLflow Documentation](https://mlflow.org/docs/latest/index.html)
- [Deepchecks Documentation](https://docs.deepchecks.com/)
- [LightGBM Documentation](https://lightgbm.readthedocs.io/)

---

## 👥 Team & Support

For questions or issues:
1. Check the troubleshooting section above
2. Review validation reports in `reports/`
3. Contact the ML Engineering team

---

## 📝 License

[Specify your license here]

---

## 🔄 Version History

### v1.0.0 (2025-12-10)
- Initial production release
- LightGBM model with ROC-AUC 0.7463
- Complete validation pipeline
- DVC and MLflow integration
- Automated testing suite
