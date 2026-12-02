# RetainIQ — Customer Retention Intelligence Platform

### Predicting Customer Churn and Supporting Data-Driven Retention Decisions

RetainIQ is a customer retention intelligence platform that helps businesses identify customers at risk of leaving, understand factors influencing their churn predictions, and generate practical retention recommendations.

The platform combines machine learning, explainable AI, historical customer analytics, and a rule-based recommendation engine to support proactive customer retention.

---

## Problem Definition

Customer churn is a major challenge for subscription-based businesses. Losing customers can result in reduced recurring revenue, increased acquisition costs, and lower customer lifetime value.

Businesses often struggle to identify customers who may leave before it happens, especially when managing large customer databases.

RetainIQ addresses this challenge by using customer data to predict potential churn risks and provide insights that support more informed retention decisions.

---

## Solution

RetainIQ provides a machine learning-based approach to customer churn prediction alongside additional analytical capabilities.

The platform allows businesses to:

- Predict individual customer churn probability.
- Analyse multiple customers through CSV uploads.
- Understand factors influencing churn predictions.
- Examine historical customer behaviour and churn patterns.
- Generate recommendations to support customer retention.

---

## Dataset Overview

RetainIQ uses two separate data sources.

### Predictive Modelling Dataset

The IBM Telco Customer Churn dataset was used to train and evaluate the machine learning model.

- Total records: 7,043
- Original columns: 21
- Model input features: 19
- Target variable: `Churn`

### Historical Analytics Dataset

The historical analytics component uses two files:

- `telecom_demographics.csv`
- `telecom_usage.csv`

These datasets are integrated using `customer_id`.

| Metric | Value |
|---|---:|
| Total Customers | 6,500 |
| Churned Customers | 1,303 |
| Retained Customers | 5,197 |
| Churn Rate | 20.05% |
| Retention Rate | 79.95% |

---

## Machine Learning Development

Two classification algorithms were evaluated:

- Logistic Regression
- Random Forest

Logistic Regression was selected based on validation Precision-Recall AUC performance.

The preprocessing pipeline includes:

- Median imputation for numerical features.
- StandardScaler for numerical features.
- Most-frequent imputation for categorical features.
- One-Hot Encoding for categorical features.

The final model was evaluated on a held-out test dataset.

### Model Performance

| Metric | Result |
|---|---:|
| Accuracy | 76.25% |
| Precision | 53.85% |
| Recall | 74.73% |
| F1-Score | 62.59% |
| ROC-AUC | 84.46% |
| PR-AUC | 65.86% |

---

## Core Features

### 1. Customer Churn Prediction

Predicts whether an individual customer is likely to churn and returns their churn probability and risk classification.

### 2. Bulk Customer Prediction

Accepts CSV uploads containing multiple customer records and generates downloadable predictions.

### 3. Historical Customer Analytics

Provides insights into customer demographics, usage patterns, churn rates, retention rates, and telecom partner performance.

### 4. Explainable AI

Uses SHAP to identify customer features contributing to individual churn predictions.

### 5. Retention Recommendations

Generates rule-based recommendations based on customer characteristics to support retention decisions.

---

## Technology Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- FastAPI
- SHAP
- Joblib
- Pydantic

---

## Project Structure

```text
CUSTOMER CHURN/
│
├── backend/
│   ├── app/
│   │   └── main.py
│   │
│   ├── retainiq_artifacts/
│   │   ├── model_comparison.csv
│   │   ├── model_metadata.json
│   │   └── retainiq_model.joblib
│   │
│   └── requirements.txt
│
├── docs/
│
├── .gitignore
├── feature_audit.py
├── inspect_data.py
├── notebook.py
├── telecom_demographics.csv
├── telecom_usage.csv
├── LICENSE
└── README.md
```

---

## Current Development Status

- Machine learning model development and evaluation.
- Individual customer churn prediction.
- Bulk CSV prediction.
- Historical customer analytics.
- SHAP-based explainability.
- Rule-based retention recommendations.

---

## Author

**Rahman Bolarinwa**

Machine Learning Engineer • Data Scientist