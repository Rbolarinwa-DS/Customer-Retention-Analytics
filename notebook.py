# 📉 Customer Churn Prediction using Machine Learning

## Executive Summary

#Customer retention is one of the most important drivers of sustainable business growth. For subscription-based businesses such as telecommunication companies, understanding why customers leave is critical for protecting revenue and improving customer satisfaction.

#This project develops a machine learning solution capable of predicting customer churn by combining customer demographic information with telecom service usage data. Beyond predictive modeling, the project demonstrates how data can be transformed into actionable business insights that support proactive customer retention strategies.

#The notebook follows a structured data science workflow consisting of data preparation, exploratory analysis, feature engineering, model development, model comparison, and business interpretation.

# Business Problem

#Customer churn represents one of the largest financial challenges facing telecommunication companies. Acquiring new customers is significantly more expensive than retaining existing ones.

#The objective of this project is to build a predictive model capable of identifying customers who are likely to discontinue their services. These predictions can help organizations proactively engage high-risk customers, improve customer satisfaction, reduce churn rates, and protect long-term revenue.

# Project Objectives

#The objectives of this project are to:

#- Understand customer churn behaviour using historical telecom data.
#- Prepare customer data for supervised machine learning.
#- Combine multiple customer datasets into a single analytical dataset.
#- Build predictive machine learning models capable of estimating churn risk.
#- Select the best-performing model.
#- Demonstrate how machine learning supports business decision-making.

# Dataset Overview

#This project utilizes two telecommunications datasets.

### Customer Demographics

#Contains demographic and account-related information describing individual customers.

### Customer Usage

#Contains customer service usage information describing how customers interact with the company's services.

#The datasets are merged using a shared customer identifier, producing a unified dataset suitable for predictive modeling.

#Each row represents an individual customer, while the target variable indicates whether the customer churned.

# Data Understanding

#Before building predictive models, it is important to understand the structure and quality of the available data.

#This stage includes:

#- Loading both datasets.
#- Inspecting dataset dimensions.
#- Reviewing available variables.
#- Checking for missing values.
#- Understanding customer churn distribution.

#Understanding the data before preprocessing helps ensure reliable model development and supports informed business analysis.

# ==========================================================
# 📦 Import Required Libraries
# ==========================================================

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score

import warnings
warnings.filterwarnings("ignore")

# Data Preparation

#Machine learning algorithms require structured numerical data.

#The first step is to load the customer demographic and telecom usage datasets before combining them into a single analytical dataset.

# ==========================================================
# 📥 Load Customer Datasets
# ==========================================================

demographics = pd.read_csv("telecom_demographics.csv")
usage = pd.read_csv("telecom_usage.csv")

print("Demographics Dataset")


print("Usage Dataset")


# ==========================================================
# 🔗 Merge Both Datasets
# ==========================================================

customer_df = demographics.merge(
    usage,
    on="customer_id"
)

print(customer_df.head())

# ==========================================================
# 📊 Dataset Information
# ==========================================================

print("Dataset Shape")
print(customer_df.shape)

print("\nColumn Names")
print(customer_df.columns)

print("\nData Types")
print(customer_df.dtypes)

print("\nMissing Values")
print(customer_df.isnull().sum())

# ==========================================================
# 📈 Customer Churn Distribution
# ==========================================================

print("Customer Churn Distribution")

churn_distribution = customer_df["churn"].value_counts(normalize=True)

print(churn_distribution)

# ==========================================================
# 🏷️ Identify Categorical Features
# ==========================================================

categorical_columns = customer_df.select_dtypes(
    include="object"
).columns

print(categorical_columns)

# ==========================================================
# ⚙️ One-Hot Encode Categorical Variables
# ==========================================================

customer_df = pd.get_dummies(
    customer_df,
    columns=categorical_columns,
    drop_first=True
)

# ==========================================================
# 🎯 Prepare Features and Target
# ==========================================================

X = customer_df.drop(
    columns=["customer_id", "churn"]
)

y = customer_df["churn"]

# ==========================================================
# 📏 Standardize Numerical Features
# ==========================================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# ==========================================================
# ✂️ Split Training and Testing Data
# ==========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

print("Training Samples:", len(X_train))
print("Testing Samples :", len(X_test))

# Exploratory Data Analysis

#Before training the models, the dataset is explored to understand customer churn and identify any potential issues that may affect predictive performance.

# ==========================================================
# 📊 Churn Distribution
# ==========================================================

print("Churn Distribution")
print(customer_df["churn"].value_counts())
print("\nPercentage Distribution")
print(customer_df["churn"].value_counts(normalize=True) * 100)

# Feature Engineering

#Categorical variables have been encoded and numerical features standardized. The processed dataset is now ready for model development.

# Model Development

#Two baseline classification models are trained and compared:

#- Logistic Regression
#- Random Forest Classifier

#Both models are evaluated using prediction accuracy.

# ==========================================================
# 🤖 Logistic Regression
# ==========================================================

logistic_model = LogisticRegression(
    random_state=42,
    max_iter=1000
)

logistic_model.fit(X_train, y_train)

logistic_predictions = logistic_model.predict(X_test)

logistic_accuracy = accuracy_score(
    y_test,
    logistic_predictions
)

print(f"Logistic Regression Accuracy: {logistic_accuracy:.4f}")

# ==========================================================
# 🌲 Random Forest Classifier
# ==========================================================

random_forest_model = RandomForestClassifier(
    random_state=42
)

random_forest_model.fit(X_train, y_train)

random_forest_predictions = random_forest_model.predict(X_test)

random_forest_accuracy = accuracy_score(
    y_test,
    random_forest_predictions
)

print(f"Random Forest Accuracy: {random_forest_accuracy:.4f}")

# Model Comparison

#The models are compared using prediction accuracy to identify the stronger baseline model.

# ==========================================================
# 📈 Compare Model Performance
# ==========================================================

comparison = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Random Forest"
    ],
    "Accuracy": [
        logistic_accuracy,
        random_forest_accuracy
    ]
})

comparison = comparison.sort_values(
    by="Accuracy",
    ascending=False
)

comparison

# ==========================================================
# 🏆 Best Performing Model
# ==========================================================

best_model = comparison.iloc[0]

print("Best Model")
print(f"Model: {best_model['Model']}")
print(f"Accuracy: {best_model['Accuracy']:.4f}")

# Business Interpretation

#The selected model can help identify customers who are more likely to churn, enabling businesses to take proactive retention measures.

#Potential applications include:

#- Prioritizing high-risk customers
#- Supporting retention campaigns
#- Improving customer satisfaction
#- Reducing customer acquisition costs
#- Supporting data-driven decision making

# Recommendations

#Based on this analysis, organizations should consider:

#- Monitoring customers with a high predicted churn risk.
#- Developing targeted retention campaigns.
#- Continuously retraining the model with updated customer data.
#- Comparing additional machine learning algorithms in future iterations.

# Conclusion

#This project demonstrates a complete machine learning workflow for customer churn prediction using customer demographic and telecom usage data.

#The analysis includes data preparation, preprocessing, model development, and comparative evaluation of multiple classification algorithms.

#While this serves as a strong baseline solution, future improvements such as additional evaluation metrics, explainability techniques, and deployment can further enhance the practical value of the model.

# ==========================================================
# 📋 Final Model Summary
# ==========================================================

print("=" * 50)
print("Customer Churn Prediction Summary")
print("=" * 50)

print(f"Best Model      : {best_model['Model']}")
print(f"Accuracy Score  : {best_model['Accuracy']:.4f}")
print("\nProject Status  : Baseline Complete")
print("Next Step       : Model Optimization")