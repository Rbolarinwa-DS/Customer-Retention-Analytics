<p align="center">

<img src="docs/image.png" width="100%"/>

# 📉 Customer Churn Prediction using Machine Learning

### Predicting Customer Churn to Support Data-Driven Retention Strategies

A machine learning solution that helps businesses identify customers at risk of leaving using demographic and telecom usage data.

</p>

---

# 🚨 Problem Definition

Customer churn is one of the biggest challenges facing subscription-based businesses. Every customer who leaves represents lost revenue, increased acquisition costs, and reduced customer lifetime value.

Because businesses often cannot manually monitor thousands of customers, identifying those most likely to churn becomes difficult. Organizations need a data-driven approach that can detect high-risk customers early enough for retention teams to intervene.

---

# 💡 Solution

This project applies supervised machine learning to predict customer churn using customer demographic information and telecom service usage records.

By learning patterns from historical customer data, the model estimates whether a customer is likely to churn, enabling businesses to make proactive retention decisions instead of reacting after customers have already left.

The project follows a complete machine learning workflow from data preparation and preprocessing to model evaluation and business interpretation.

---

# 📊 Dataset Overview

The dataset was created by combining customer demographic information with telecom service usage records using a unique customer identifier.

### Dataset Statistics

| Metric | Value |
|---------|------:|
| Total Customers | **6,500** |
| Features | **13** |
| Missing Values | **0** |

### Available Features

- Telecom Partner
- Gender
- Age
- State
- City
- Registration Event
- Number of Dependents
- Estimated Salary
- Calls Made
- SMS Sent
- Data Usage

### Target Variable

**Churn**

- 0 → Customer Retained
- 1 → Customer Churned

---

# 🔍 Exploratory Data Analysis

The dataset was explored to understand customer behavior before model development.

The analysis included:

- Dataset inspection
- Missing value verification
- Feature exploration
- Customer churn distribution
- Dataset quality assessment

The analysis confirmed that the dataset contained no missing values and was suitable for machine learning.

---

# ⚙️ Data Preparation

The following preprocessing steps were performed before training the models:

- Dataset integration
- One-Hot Encoding of categorical variables
- Standardization using StandardScaler
- Train/Test split
- Feature preparation for supervised learning

---

# 🤖 Model Development

Two supervised machine learning models were developed and evaluated.

| Model | Accuracy |
|---------|----------:|
| Logistic Regression | **73.48%** |
| Random Forest | **79.88%** |

### 🏆 Best Performing Model

**Random Forest Classifier**

The Random Forest model achieved the highest predictive performance and was selected as the final model for this project.

---

# 📈 Results

The trained model successfully identified customer churn patterns using historical customer information.

Key outcomes include:

- Customer datasets successfully integrated.
- Customer churn rate identified at **20.05%**.
- Random Forest outperformed Logistic Regression.
- Achieved **79.88%** prediction accuracy.
- Demonstrated a complete end-to-end machine learning workflow.

---

# 💼 Business Impact

Predictive churn models enable organizations to move from reactive customer management to proactive retention strategies.

Potential applications include:

- Customer retention campaigns
- Marketing resource allocation
- Customer segmentation
- Revenue protection
- Customer satisfaction improvement

The model serves as a decision-support tool that helps organizations identify customers requiring attention before they leave.

---

# 🏗️ Technology Stack

### Machine Learning

- Python
- Pandas
- NumPy
- Scikit-learn

### Models

- Logistic Regression
- Random Forest Classifier

### Data Preparation

- One-Hot Encoding
- StandardScaler

### Development

- Jupyter Notebook

---

# 📂 Project Structure

```text
Customer-Churn-Prediction/

├── data/
├── notebooks/
├── README.md
└── requirements.txt
```

---

# 🚀 Future Improvements

Potential enhancements include:

- Hyperparameter optimization
- Additional evaluation metrics (Precision, Recall, F1-Score, ROC-AUC)
- Feature importance analysis
- Explainable AI (SHAP)
- Model deployment with FastAPI
- Interactive business dashboard

---

# 👨‍💻 Author

**Rahman Bolarinwa**

Machine Learning Engineer • Data Scientist

Building practical machine learning solutions from data to deployment.