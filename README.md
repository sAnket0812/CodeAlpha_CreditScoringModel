
# CreditRisk AI – Intelligent Credit Scoring System

![Python](https://img.shields.io/badge/Python-3.13-blue)
![Machine Learning](https://img.shields.io/badge/Machine-Learning-orange)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-green)
![Streamlit](https://img.shields.io/badge/Framework-Streamlit-red)
![Tests](https://img.shields.io/badge/Tests-52%20Passed-brightgreen)
![Core Coverage](https://img.shields.io/badge/Core%20Coverage-99%25-brightgreen)

## Project Overview

CreditRisk AI is an explainable machine learning system
developed as part of the CodeAlpha Machine Learning
Internship.

The system analyses historical credit card financial
information to predict next-month credit default and
provides explanations using SHAP.

It includes data preprocessing, exploratory data analysis,
feature engineering, model training, optimization,
fairness analysis, automated testing and an interactive
Streamlit dashboard.

## Key Features

- Real-world financial dataset with 30,000 records
- Data validation and preprocessing
- Exploratory data analysis
- Automated financial feature engineering
- Comparison of four machine learning algorithms
- Class imbalance handling
- Hyperparameter tuning
- Classification threshold optimization
- Explainable AI using SHAP
- Demographic fairness analysis
- Interactive Streamlit dashboard
- Automated unit and integration testing

## Machine Learning Models

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. XGBoost

The selected final model is Advanced XGBoost.

## Dataset

Default of Credit Card Clients Dataset

Source: UCI Machine Learning Repository

Dataset creator: I-Cheng Yeh (2009)

https://archive.ics.uci.edu/dataset/350/defaultofcreditcardclients

Dataset license: CC BY 4.0

- Total records: 30,000
- Original input features: 23
- Financial input features retained: 19
- Engineered features: 8
- Final model input features: 27
- Target variable: DEFAULT

The dataset contains historical credit card records
from Taiwan.

## Dataset Distribution

| Class | Records | Percentage |
|-------|---------|------------|
| Non-Default | 23,364 | 77.88% |
| Default | 6,636 | 22.12% |

## Dataset Splitting

| Partition | Records |
|-----------|---------|
| Training | 18,001 |
| Validation | 5,993 |
| Testing | 6,006 |

Stratified group-based splitting was used to prevent
identical financial inputs from appearing in separate
dataset partitions.

## Feature Engineering

The following additional features were created:

- AVG_BILL_AMT
- AVG_PAY_AMT
- RECENT_UTILIZATION
- AVG_UTILIZATION
- DELAYED_MONTHS
- MAX_DELAY
- ZERO_PAYMENT_MONTHS
- BILL_CHANGE_RATIO

## Baseline Model Comparison

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|----------|-----------|--------|----|---------|
| Logistic Regression | 80.98% | 65.30% | 29.94% | 0.4105 | 0.7590 |
| Decision Tree | 81.55% | 63.75% | 38.46% | 0.4798 | 0.7509 |
| Random Forest | 81.50% | 64.52% | 36.35% | 0.4650 | 0.7686 |
| XGBoost | 81.34% | 63.90% | 36.05% | 0.4609 | 0.7764 |

The baseline comparison was performed using validation data.

## Model Optimization

The optimization process included class weighting,
manual hyperparameter search and classification
threshold optimization.

| Metric | Baseline | Optimized |
|--------|----------|-----------|
| Accuracy | 81.34% | 79.86% |
| Recall | 36.05% | 55.20% |
| F1 Score | 0.4609 | 0.5481 |
| ROC-AUC | 0.7764 | 0.7774 |
| False Negatives | 848 | 594 |

Recall improved by approximately 19.16 percentage
points on the validation dataset.

The improvement involved a trade-off in precision
and accuracy.

## Final Test Performance

| Metric | Result |
|--------|--------|
| Model | Advanced XGBoost |
| Test Records | 6,006 |
| Accuracy | 79.32% |
| Precision | 53.25% |
| Recall | 54.14% |
| F1 Score | 0.5369 |
| ROC-AUC | 0.7856 |
| Average Precision | 0.5558 |
| Decision Threshold | 0.5994 |

### Confusion Matrix

![Confusion Matrix](reports/final_testing/final_confusion_matrix.png)

### ROC Curve

![ROC Curve](reports/final_testing/final_roc_curve.png)

## Explainable AI

SHAP was used to analyse global feature importance
and explain individual model predictions.

The five most influential features were:

1. Recent repayment status
2. Number of delayed months
3. Maximum repayment delay
4. Recent credit utilization
5. Average credit utilization

![SHAP Feature Importance](reports/explainability/shap_feature_importance.png)

## Fairness Analysis

Demographic attributes were excluded from model inputs
and retained separately for performance auditing.

| Attribute | Parity Gap | Recall Gap | FPR Gap |
|-----------|------------|------------|---------|
| Gender | 4.79 pp | 0.08 pp | 4.14 pp |
| Age Group | 9.38 pp | 14.84 pp | 4.12 pp |
| Education | 10.63 pp | 11.57 pp | 5.35 pp |
| Marital Status | 11.47 pp | 13.25 pp | 3.36 pp |

Observed group differences require further investigation.
Excluding demographic attributes does not guarantee
fairness.

## Streamlit Dashboard

The interactive application provides four sections:

- Overview
- Prediction Engine
- Model Analytics
- Explainable AI

The prediction engine automatically creates the
required financial features and returns model scores,
predicted classes and SHAP explanations.


## Application Screenshots

### Overview Dashboard
![Overview](screenshots/overview.png)

### Financial Input Form
![Financial Input](screenshots/prediction_form.png)

### Credit Default Prediction
![Prediction](screenshots/prediction.png)

### SHAP Prediction Explanation
![SHAP](screenshots/prediction_shap.png)

### Model Analytics
![Analytics](screenshots/analytics.png)

### Explainable AI
![Explainable AI](screenshots/explainability.png)

### Demographic Fairness Audit
![Fairness Audit](screenshots/fairness.png)


## Automated Testing

| Parameter | Result |
|-----------|--------|
| Total Tests | 52 |
| Passed | 52 |
| Failed | 0 |
| Feature Engineering Coverage | 98% |
| Prediction Engine Coverage | 99% |
| Combined Core Module Coverage | 99% |

Coverage refers specifically to the feature engineering
and prediction engine modules.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Matplotlib
- Seaborn
- SHAP
- Streamlit
- Joblib
- Pytest

## Project Structure

```text
CodeAlpha_CreditScoringModel/
├── data/
├── models/
├── notebooks/
├── reports/
├── src/
│   ├── data_loader.py
│   ├── data_validation.py
│   ├── data_preprocessing.py
│   ├── exploratory_data_analysis.py
│   ├── feature_engineering.py
│   ├── split_data.py
│   ├── model_training.py
│   ├── model_evaluation.py
│   ├── model_optimization.py
│   ├── final_model_testing.py
│   ├── model_explainability.py
│   ├── prediction_engine.py
│   └── fairness_analysis.py
├── tests/
│   ├── test_data_integrity.py
│   ├── test_feature_engineering.py
│   ├── test_prediction_engine.py
│   └── test_integration.py
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Create and activate a virtual environment:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Download the original Excel dataset from UCI.

Create the data directory if it does not exist and
save the dataset as:

```text
data/credit_data.xls
```

## Reproduce the ML Pipeline

Datasets and trained model binaries are not included
in the repository. Generate them by executing:

```powershell
python -m src.data_loader
python -m src.data_validation
python -m src.data_preprocessing
python -m src.exploratory_data_analysis
python -m src.feature_engineering
python -m src.split_data
python -m src.model_training
python -m src.model_evaluation
python -m src.model_optimization
python -m src.final_model_testing
python -m src.model_explainability
python -m src.fairness_analysis
```

## Run the Application

```powershell
python -m streamlit run app.py
```

## Run Automated Tests

```powershell
python -m pytest tests -v
```

## Generate Coverage Report

```powershell
python -m pytest tests --cov=src.feature_engineering --cov=src.prediction_engine --cov-report=term-missing --cov-report=html:reports/coverage
```

## Limitations

- The model was trained on historical Taiwanese credit data.
- Model scores are not calibrated default probabilities.
- The model misses a significant proportion of actual defaults.
- Demographic performance differences remain.
- Exploratory analysis was conducted before dataset splitting.
- The system is intended for educational demonstrations,
  not actual credit approval or lending decisions.

## Developer

Sanket Sawant

Information Technology Engineering Student

Machine Learning Intern – CodeAlpha

GitHub: https://github.com/sAnket0812

## Acknowledgements

- CodeAlpha
- UCI Machine Learning Repository
- Python Open Source Community
