# Validation Guide - Deepchecks Integration

## 🎯 Overview

This project includes comprehensive validation using **Deepchecks** - an industry-standard tool for ML validation. All validation scripts are production-ready and integrated with the MLOps pipeline.

---

## ✅ What Validation Scripts Are Included

### 1. **Data Validation** (`validation/data_validation.py`)
**Purpose:** Validate data quality before training or inference

**Deepchecks Suites Used:**
- ✅ **Data Integrity Suite** - Checks for data quality issues

**Custom Validations:**
- ✅ Schema validation (columns, types, ranges)
- ✅ Missing value analysis
- ✅ Duplicate detection
- ✅ Outlier detection (IQR method)
- ✅ Category validation for categorical features
- ✅ Target distribution validation
- ✅ Class imbalance checks

**Outputs:**
- `reports/validation_reports/data_validation_metrics.json` - Detailed metrics
- `reports/validation_reports/data_validation_deepchecks.html` - Visual report

---

### 2. **Model Validation** (`validation/model_validation.py`)
**Purpose:** Validate model performance and quality before deployment

**Deepchecks Suites Used:**
- ✅ **Model Evaluation Suite** - Comprehensive model quality checks

**Custom Validations:**
- ✅ Performance threshold validation (ROC-AUC, F1, Precision, Recall)
- ✅ Production model comparison
- ✅ Prediction distribution analysis
- ✅ Confusion matrix analysis
- ✅ Classification report generation

**Outputs:**
- `reports/validation_reports/model_validation_metrics.json` - Detailed metrics
- `reports/validation_reports/model_validation_deepchecks.html` - Visual report

---

### 3. **Comprehensive Validation** (`validation/comprehensive_validation.py`)
**Purpose:** Orchestrate all validations in sequence

**What it does:**
- ✅ Runs data validation
- ✅ Runs model validation
- ✅ Generates comprehensive summary report
- ✅ Provides overall PASS/FAIL status

**Outputs:**
- `reports/validation_reports/comprehensive_validation_report.json` - Summary

---

## 🚀 How to Run Validations

### **Option 1: Individual Validations**

#### Run Data Validation:
```bash
python validation/data_validation.py \
    --data-path data/raw/Healthcare\ Workforce\ Mental\ Health\ Dataset.csv \
    --target-col "Turnover Intention"
```

#### Run Model Validation:
```bash
python validation/model_validation.py \
    --model-path models/best_model_final.pkl \
    --X-test data/processed/X_test.csv \
    --y-test data/processed/y_test.csv
```

---

### **Option 2: Comprehensive Validation (Recommended)**

```bash
# Run all validations at once
python validation/comprehensive_validation.py
```

This will:
1. ✓ Validate data quality
2. ✓ Validate model performance
3. ✓ Generate all reports
4. ✓ Provide overall status

---

### **Option 3: Using DVC Pipeline**

```bash
# Run specific validation stage
dvc repro data_validation
dvc repro model_validation

# Run entire pipeline
dvc repro
```

---

## 📊 Deepchecks Validation Details

### **Data Integrity Suite** (in data_validation.py)

The Deepchecks Data Integrity Suite includes:

1. **String Mismatch** - Detects string values in numeric columns
2. **Mixed Data Types** - Identifies mixed data types in columns
3. **Data Duplicates** - Finds duplicate rows
4. **Conflicting Labels** - Detects conflicting labels for identical features
5. **Is Single Value** - Checks for columns with only one unique value
6. **Special Characters** - Identifies unusual characters
7. **String Length Out of Bounds** - Detects abnormal string lengths
8. **Outlier Sample Detection** - Identifies outlier samples

**Configuration:**
```python
from deepchecks.tabular.suites import data_integrity

# Create Dataset
dataset = Dataset(df, label=target_col, cat_features=[])

# Run suite
suite = data_integrity()
result = suite.run(dataset)

# Check if passed
passed = result.passed()
```

---

### **Model Evaluation Suite** (in model_validation.py)

The Deepchecks Model Evaluation Suite includes:

1. **Confusion Matrix Report** - Detailed confusion matrix analysis
2. **ROC Report** - ROC curve and AUC score analysis
3. **Calibration Score** - Model calibration quality
4. **Prediction Drift** - Distribution of predictions
5. **Weak Segments Performance** - Identifies segments with poor performance
6. **Performance Report** - Overall performance metrics
7. **Simple Model Comparison** - Compares with baseline

**Configuration:**
```python
from deepchecks.tabular.suites import model_evaluation

# Create Dataset with predictions
dataset = Dataset(X_test, label=y_test, cat_features=[])

# Run suite
suite = model_evaluation()
result = suite.run(dataset, model)

# Check if passed
passed = result.passed()
```

---

## 🎯 Validation Gates

The validation pipeline implements **4 quality gates**:

### **Gate 1: Schema Validation** ✅
- Expected columns present
- Correct data types
- Values within expected ranges
- Valid categories

**Failure Action:** Stop pipeline, generate report

---

### **Gate 2: Data Quality Validation** ✅
- No excessive missing values (< 0%)
- Duplicate percentage acceptable (< 1%)
- Outliers within limits (< 5% per feature)
- Class balance acceptable

**Failure Action:** Stop pipeline, generate report

---

### **Gate 3: Performance Thresholds** ✅
Minimum requirements:
- ROC-AUC ≥ 0.70
- F1-Score ≥ 0.75
- Precision ≥ 0.70
- Recall ≥ 0.70
- Accuracy ≥ 0.70

**Failure Action:** Don't deploy, generate report

---

### **Gate 4: Production Comparison** ✅
- New model must improve ROC-AUC by ≥ 1% over production
- No significant degradation in other metrics

**Failure Action:** Don't deploy, review required

---

## 📁 Validation Reports

All validation outputs are saved to `reports/validation_reports/`:

### **JSON Reports** (Machine-readable)
```
reports/validation_reports/
├── data_validation_metrics.json           # Data validation results
├── model_validation_metrics.json          # Model validation results
└── comprehensive_validation_report.json   # Overall summary
```

### **HTML Reports** (Human-readable with visualizations)
```
reports/validation_reports/
├── data_validation_deepchecks.html        # Deepchecks data report
└── model_validation_deepchecks.html       # Deepchecks model report
```

**To view HTML reports:**
```bash
# Open in browser
open reports/validation_reports/data_validation_deepchecks.html
open reports/validation_reports/model_validation_deepchecks.html
```

---

## 🔧 Configuration

### **Data Schema** (`config/data_schema.yaml`)

Defines expected data format:
```yaml
raw_features:
  expected_count: 8
  required_columns:
    - name: "Stress Level"
      type: "numeric"
      range: [1, 10]
    # ... more features
```

### **Performance Thresholds** (`config/model_thresholds.yaml`)

Defines quality gates:
```yaml
minimum_requirements:
  roc_auc: 0.70
  f1_score: 0.75
  precision: 0.70
  recall: 0.70

production_deployment:
  roc_auc: 0.7463  # Current production
  minimum_improvement: 0.01  # 1% required
```

---

## 🎓 Example Workflow

### **Complete Validation Workflow:**

```bash
# Step 1: Run data validation
python validation/data_validation.py \
    --data-path data/raw/Healthcare\ Workforce\ Mental\ Health\ Dataset.csv \
    --target-col "Turnover Intention"

# Check result
echo $?  # 0 = PASS, 1 = FAIL

# Step 2: If data validation passed, run preprocessing
python src/preprocessing.py

# Step 3: Train model (if you have src/train.py)
# python src/train.py

# Step 4: Run model validation
python validation/model_validation.py

# Step 5: Review reports
open reports/validation_reports/data_validation_deepchecks.html
open reports/validation_reports/model_validation_deepchecks.html
```

---

### **Automated Validation with DVC:**

```bash
# Run entire pipeline with validation gates
dvc repro

# DVC will:
# 1. Run data_validation stage
#    - If FAIL: pipeline stops
# 2. Run preprocessing stage
# 3. Run model_validation stage
#    - If FAIL: deployment blocked
```

---

## 🚨 Understanding Validation Failures

### **Data Validation Failure Examples:**

```json
{
  "status": "FAIL",
  "errors": [
    "Column 'Stress Level' has 15 null values but is not nullable",
    "Column 'Employee Type' has unexpected categories: {'Contractor'}"
  ]
}
```

**Action:** Fix data quality issues before proceeding

---

### **Model Validation Failure Examples:**

```json
{
  "status": "FAIL",
  "errors": [
    "roc_auc (0.6850) below threshold (0.7000)",
    "Model does not outperform production"
  ],
  "recommendation": "DON'T DEPLOY - Model does not meet requirements"
}
```

**Action:** Retrain model or tune hyperparameters

---

## 💡 Best Practices

### **1. Always Run Validation Before Deployment**
```bash
# Before deploying any model
python validation/comprehensive_validation.py
```

### **2. Review HTML Reports**
- Deepchecks HTML reports provide visual insights
- Easy to share with stakeholders
- Identify specific issues quickly

### **3. Track Validation Metrics**
- Store validation results in version control
- Track validation trends over time
- Use DVC to version data alongside validation results

### **4. Customize Thresholds**
- Adjust `config/model_thresholds.yaml` based on business requirements
- Higher recall for critical applications
- Higher precision to reduce false alarms

---

## 📞 DagsHub Integration

### **Pushing Validation Reports to DagsHub:**

```bash
# Initialize DVC with DagsHub remote
dvc remote add -d dagshub https://dagshub.com/your-username/mlops2.dvc
dvc remote modify dagshub --local auth basic
dvc remote modify dagshub --local user your-username
dvc remote modify dagshub --local password your-token

# Push data and reports
dvc push

# Commit validation metrics
git add reports/validation_reports/*.json dvc.lock
git commit -m "Add validation results"
git push
```

### **Viewing in DagsHub:**
- Validation metrics tracked as DVC metrics
- Compare validation across experiments
- View trends in model performance

---

## ✅ Checklist for Engineering Team

Before using validation scripts:

- [ ] Install Deepchecks: `pip install deepchecks`
- [ ] Install all dependencies: `pip install -r requirements.txt`
- [ ] Configure thresholds in `config/model_thresholds.yaml`
- [ ] Update data schema in `config/data_schema.yaml` if needed
- [ ] Run test validation to ensure everything works
- [ ] Review and understand HTML reports
- [ ] Integrate validation into DagsHub workflow

---

## 🎉 Summary

**What You Have:**
- ✅ **3 validation scripts** ready to use
- ✅ **Deepchecks integration** in data and model validation
- ✅ **4 quality gates** enforcing standards
- ✅ **JSON + HTML reports** for analysis
- ✅ **DVC pipeline** integration
- ✅ **Configurable thresholds** via YAML

**Ready for:**
- ✅ Automated validation in DagsHub
- ✅ Data quality monitoring
- ✅ Model performance tracking
- ✅ Production deployment gates
- ✅ Continuous validation in CI/CD

---

**All validation scripts are production-ready and follow MLOps best practices!** 🚀
