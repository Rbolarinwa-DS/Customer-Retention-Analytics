# RetainIQ 📡

### Know who is about to leave, understand why, and act before they do.

**RetainIQ is an AI-powered customer churn prediction and retention intelligence platform built for telecommunications businesses. It predicts which customers are at risk of leaving, explains the factors behind each prediction, suggests practical retention actions, and presents churn analytics through an interactive web interface.**

<p align="center">
  <a href="https://retain-i.lovable.app/">
    <img src="https://img.shields.io/badge/Live%20Demo-Try%20RetainIQ-0A7B83?style=for-the-badge" alt="Try RetainIQ" />
  </a>
  <a href="https://retainiq-api-4dhf.onrender.com/health">
    <img src="https://img.shields.io/badge/API-Health%20Check-2E8B57?style=for-the-badge" alt="API health check" />
  </a>
</p>

<p align="center">
  <a href="https://retain-i.lovable.app/">Live Application</a> ·
  <a href="https://retainiq-api-4dhf.onrender.com">Backend API</a> ·
  <a href="https://retainiq-api-4dhf.onrender.com/docs">API Docs</a> ·
  <a href="https://github.com/Rbolarinwa-DS/Customer-Retention-Analytics">Repository</a> ·
  <a href="https://github.com/Rbolarinwa-DS">GitHub Profile</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/ML-Scikit--learn%20%7C%20Logistic%20Regression-F7931E?logo=scikitlearn&logoColor=white" alt="Scikit-learn and Logistic Regression" />
  <img src="https://img.shields.io/badge/Explainability-SHAP-6366F1" alt="SHAP explainability" />
  <img src="https://img.shields.io/badge/Database-Neon%20PostgreSQL-008CC1?logo=postgresql&logoColor=white" alt="PostgreSQL" />
  <img src="https://img.shields.io/badge/Frontend-React%20%7C%20TypeScript-3178C6?logo=typescript&logoColor=white" alt="React and TypeScript" />
</p>

> **Scope notice:** RetainIQ is a decision-support tool designed exclusively for telecommunications businesses. Its model is trained on telecommunications customer data and expects a specific 19-feature input schema. It predicts probabilities, not certainties, and is not intended for datasets from unrelated industries.

---

## Table of Contents

- [Live Demo and Screenshots](#live-demo-and-screenshots)
- [Project Overview](#project-overview)
- [The Problem](#the-problem)
- [Project Objectives](#project-objectives)
- [Key Features](#key-features)
- [How It Works](#how-it-works)
- [System Architecture](#system-architecture)
- [Technology Stack](#technology-stack)
- [Machine Learning Model](#machine-learning-model)
- [Backend API](#backend-api)
- [Database and Prediction History](#database-and-prediction-history)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Environment Variables](#environment-variables)
- [Running with Docker](#running-with-docker)
- [Testing](#testing)
- [Scope, Limitations, and Responsible Use](#scope-limitations-and-responsible-use)
- [Current Project Status](#current-project-status)
- [Future Improvements](#future-improvements)
- [Author](#author)

---

## Live Demo and Screenshots

**[Launch RetainIQ →](https://retain-i.lovable.app/)**

A web interface connects to a Python backend that handles input validation, preprocessing, churn prediction, SHAP-based explanation, retention recommendations, analytics, and prediction history.

| Service | Link |
|---|---|
| Frontend | [retain-i.lovable.app](https://retain-i.lovable.app/) |
| Backend API | [retainiq-api-4dhf.onrender.com](https://retainiq-api-4dhf.onrender.com) |
| Health check | [/health](https://retainiq-api-4dhf.onrender.com/health) |

A reachable frontend does not guarantee that the backend, model, and database are all working. If the hosting plan puts idle services to sleep, the first request after a quiet period may be slow.

### 1. Overview

The landing page you see first. It introduces RetainIQ and its focus on telecommunications churn prediction and retention.

![RetainIQ overview page](docs/overview.png)

### 2. Churn prediction

Enter customer details to receive a churn probability, a predicted outcome, and a risk classification. The screenshot shows a prediction produced from limited customer information.

![RetainIQ churn prediction](docs/PREDICTION.png)

### 3. Explainability

Shows why a particular customer was scored as likely to churn, using SHAP contributions that rank the customer features pushing the prediction up or down.

![RetainIQ explainability](docs/explainability.png)

### 4. Retention recommendations

Lists the actions suggested to keep the customer, each tied to the risk signal that triggered it.

![RetainIQ retention recommendations](docs/recommendations.png)

### 5. Bulk prediction

Upload a CSV of customers and see which records are predicted to churn and which are not, with a downloadable results file.

![RetainIQ bulk prediction](docs/bulk.png)

### 6. Customer history

Shows the stored history of individual predictions, including the outcome, probability, and risk classification.

![RetainIQ customer history](docs/history.png)

---

## Project Overview

RetainIQ is a customer retention intelligence platform focused on telecommunications churn.

Rather than only returning a probability, the backend runs a prediction-and-insight workflow. It validates the submitted customer record, applies the same preprocessing used during training, estimates churn probability with a trained model, classifies risk using a threshold chosen during evaluation, explains the prediction with SHAP, and applies business rules to suggest retention actions.

The aim is a churn tool that is more interpretable, actionable, and maintainable than a standalone model.

**The project combines:**

- **Machine learning** to estimate the probability that a telecommunications customer will churn
- **Data preprocessing pipelines** that keep training and inference transformations consistent
- **Explainable AI (SHAP)** to show which customer features influenced each prediction
- **Rule-based recommendations** that turn identified risk signals into possible retention actions
- **Historical analytics** to present churn and retention patterns across a customer base
- **Bulk processing** of CSV files for portfolio-level scoring
- **Backend engineering** with a FastAPI service
- **Database integration** to store individual prediction history
- **Deployment** of a hosted frontend, a separate backend, and a managed database

---

## The Problem

Customer churn is a major challenge for telecommunications companies. Customers can switch providers because of pricing, service quality, contract flexibility, customer support, and other factors. Each lost subscriber means lost recurring revenue and a higher acquisition cost to replace them.

Businesses often run into:

- Not knowing which customers are likely to leave until they already have
- Difficulty recognising patterns associated with churn across large customer bases
- Predictions that give a score but no explanation
- No clear way to prioritise which customers need retention attention
- Retention actions that are generic instead of tied to a customer's actual risk signals

A traditional report describes what already happened. A standalone model gives a probability without context. RetainIQ sits between the two: a prediction paired with an explanation, a risk classification, and suggested actions.

## Project Objectives

1. Predict the likelihood that an individual telecommunications customer will churn
2. Support bulk prediction through CSV upload
3. Classify customers into risk levels using a threshold selected during model evaluation
4. Explain individual predictions with SHAP instead of returning a bare probability
5. Generate prioritised retention recommendations tied to identified risk signals
6. Present historical churn and retention analytics
7. Store individual prediction records in a relational database
8. Provide a backend that can be tested, maintained, and extended
9. Demonstrate how machine learning, explainability, APIs, databases, and deployment fit together in one application

---

## Key Features

- **Individual churn prediction:** Accepts 19 customer attributes covering demographics, tenure, services, contract, billing, payment method, and charges. Returns a churn probability, a predicted outcome, and a risk classification.
- **Risk classification:** Compares the predicted probability with a configured decision threshold of about 0.5397, selected during evaluation instead of defaulting to 0.50. At or above the threshold is High Risk; below it is Low Risk.
- **Prediction explainability:** Uses SHAP to show which features contributed to a customer's prediction, including the baseline output, the customer-specific output, and top and full feature contributions. Explanations are on the model's log-odds scale.
- **Retention recommendations:** A rule-based engine evaluates signals such as month-to-month contracts, short tenure, no technical support, no online security, and electronic-check payment. Recommendations are prioritised and explain which conditions triggered them.
- **Bulk customer prediction:** Upload a CSV and receive a downloadable CSV containing the original fields plus churn probability, prediction, prediction label, and risk classification.
- **Customer analytics:** Endpoints present total customers, churned and retained counts, churn and retention rates, demographics, average usage, and partner-related analytics, based on historical telecommunications datasets.
- **Prediction history:** Individual predictions are stored in PostgreSQL with identifier, outcome, probability, risk classification, model information, input features, and timestamp, with pagination.
- **REST API:** FastAPI exposes the backend so the frontend and backend can be developed, tested, and deployed independently.
- **Deployable architecture:** Hosted frontend, separately hosted backend, managed PostgreSQL, and a Dockerfile for a reproducible backend environment.

---

## How It Works

Each stage has a single responsibility.

1. **Submit:** The frontend sends a customer record (or a CSV file) to the backend API.
2. **Validate:** Pydantic checks the record against the expected 19-feature schema.
3. **Preprocess:** The pipeline fitted during training applies median imputation and scaling to numerical features, and most-frequent imputation and one-hot encoding to categorical features.
4. **Predict:** The trained Logistic Regression model estimates churn probability.
5. **Classify:** The probability is compared with the configured threshold to assign High or Low risk.
6. **Explain (on request):** SHAP identifies the features that influenced the prediction.
7. **Recommend (on request):** The rule-based engine evaluates risk signals and returns prioritised actions.
8. **Store:** Individual prediction records are saved to PostgreSQL.
9. **Deliver:** The backend returns the result, and the frontend presents predictions, explanations, recommendations, history, and analytics.

Not every request runs every stage. Explanation and recommendations are available through their own endpoints, and bulk prediction returns prediction results only.

---

## System Architecture

```mermaid
flowchart TD
    A[User] --> B[React Frontend]
    B --> C[FastAPI Backend]

    C --> D[Input Validation - Pydantic]
    D --> E[Preprocessing Pipeline]
    E --> F[Logistic Regression Model]
    F --> G[Threshold-Based Risk Classification]

    G --> H[Prediction Response]
    G --> I[(Neon PostgreSQL - Prediction History)]

    D --> J[SHAP Explainer]
    J --> K[Feature Contributions]

    D --> L[Rule-Based Recommendation Engine]
    L --> M[Prioritised Retention Actions]

    C --> N[Bulk CSV Prediction]
    N --> O[Downloadable Results CSV]

    C --> P[Analytics Service]
    P --> Q[Historical Telecom Datasets]

    H --> B
    K --> B
    M --> B
    O --> B
    P --> B
    B --> A
```

*Logical overview. The implementation determines the exact order and dependencies.*

### Responsibilities

| Component | Responsibility |
|---|---|
| Input validator (Pydantic) | Check that customer records match the expected schema |
| Preprocessing pipeline | Impute, scale, and encode features consistently with training |
| Logistic Regression model | Estimate churn probability |
| Risk classifier | Compare probability with the configured threshold |
| SHAP explainer | Identify the features influencing a prediction |
| Recommendation engine | Map risk signals to prioritised retention actions using business rules |
| Bulk prediction handler | Score uploaded CSV files and return a results CSV |
| Analytics service | Compute churn and retention statistics from historical datasets |
| History service | Store and retrieve individual prediction records |
| FastAPI application | Expose functionality over HTTP |
| PostgreSQL | Persist prediction history |

This separation makes component-level testing possible. It does not by itself make the predictions accurate for every business.

---

## Technology Stack

| Layer | Technology | Purpose |
|---|---|---|
| Frontend | React, TypeScript, Vite | Component-based, typed interface |
| Frontend | Tailwind CSS, shadcn/ui | Styling and UI components |
| Frontend | Recharts, TanStack React Query, Lucide React | Charts, API state management, icons |
| Frontend | Lovable | Development and hosting workflow |
| Backend | Python, FastAPI, Uvicorn | API and orchestration |
| Validation | Pydantic | Input schema validation |
| Machine learning | Scikit-learn, Logistic Regression | Churn model and preprocessing pipeline |
| Explainability | SHAP | Per-prediction feature contributions |
| Data | Pandas, NumPy, Joblib | Data handling and model persistence |
| Data | PostgreSQL on Neon, SQLAlchemy | Relational storage and ORM |
| Data | Alembic | Database migrations |
| Deployment | Docker, Render | Containerized backend and hosting |
| Tooling | Git, GitHub | Version control |

Check the repository's dependency files for exact versions.

---

## Machine Learning Model

### Datasets

RetainIQ uses two separate data sources for two separate purposes.

**Predictive modelling dataset:** the [IBM Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn), used to train and evaluate the model.

| Item | Value |
|---|---:|
| Total records | 7,043 |
| Original columns | 21 |
| Model input features | 19 |
| Target variable | `Churn` |

**Historical analytics dataset:** `telecom_demographics.csv` and `telecom_usage.csv`, joined on `customer_id`, used for the analytics dashboard.

| Metric | Value |
|---|---:|
| Total customers | 6,500 |
| Churned customers | 1,303 |
| Retained customers | 5,197 |
| Churn rate | 20.05% |
| Retention rate | 79.95% |

The analytics endpoint uses these historical datasets. It does not aggregate live prediction-history records.

### Model selection

Logistic Regression and Random Forest were evaluated. Logistic Regression was selected based on validation Precision-Recall AUC, and it also offers probability estimates, interpretability, and lightweight inference.

### Input features

**Numerical:** `SeniorCitizen`, `tenure`, `MonthlyCharges`, `TotalCharges`

**Categorical:** `gender`, `Partner`, `Dependents`, `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling`, `PaymentMethod`

### Preprocessing

- Median imputation and `StandardScaler` for numerical features
- Most-frequent imputation and `OneHotEncoder` (with unknown-category handling) for categorical features

Preprocessing and classification are combined in one pipeline so inference uses the same transformations as training.

### Classification threshold

```text
0.5397463364144385
```

The threshold was chosen during model evaluation instead of using the default 0.50.

### Evaluation results

Results on the held-out test set:

| Metric | Score |
|---|---:|
| Accuracy | 76.25% |
| Precision | 53.85% |
| Recall | 74.73% |
| F1-Score | 62.59% |
| ROC-AUC | 84.46% |
| PR-AUC | 65.86% |

| | Predicted Retained | Predicted Churn |
|---|---:|---:|
| **Actual Retained** | 596 | 180 |
| **Actual Churn** | 71 | 210 |

**Interpretation.** A ROC-AUC of about 0.84 indicates useful discrimination between customers who churn and those who stay. The recall of 74.73% means the model caught a substantial share of actual churners. The precision of 53.85% means that nearly half of the customers flagged as high risk did not churn in the test data. This trade-off matters in retention work: a business must weigh the cost of unnecessary retention offers against the cost of missing customers who leave. The model should be treated as decision support, not an infallible predictor.

---

## Backend API

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/` | API information and service status |
| `GET` | `/health` | Backend and model health check |
| `GET` | `/analytics` | Telecommunications churn and retention analytics |
| `POST` | `/predict` | Predict churn for an individual customer |
| `POST` | `/predict/bulk` | Predict churn for a CSV of customers |
| `POST` | `/explain` | Prediction with SHAP feature contributions |
| `POST` | `/recommendations` | Prediction with churn signals and retention recommendations |
| `GET` | `/history` | Retrieve stored prediction history |

### Example prediction request

```http
POST /predict
Content-Type: application/json
```

```json
{
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "No",
  "tenure": 5,
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "Fiber optic",
  "OnlineSecurity": "No",
  "OnlineBackup": "No",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "Yes",
  "StreamingMovies": "No",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 85.5,
  "TotalCharges": 420.75
}
```

All 19 fields are required. The values above are an illustrative customer, and the interactive documentation shows the exact schema and accepted values.

The response contains the prediction result, churn probability, risk classification, the threshold used, model information, and the prediction-history status.

### Other endpoints

- **`POST /explain`** accepts the same schema and returns the prediction alongside SHAP-based feature contributions.
- **`POST /recommendations`** accepts the same schema and returns the prediction, the relevant churn signals, and prioritised retention recommendations.
- **`GET /history`** supports pagination, for example `/history?limit=20&offset=0`.
- **`POST /predict/bulk`** accepts a CSV file through a multipart form-data field named `file` and returns a downloadable CSV with the original data plus churn probability, prediction, prediction label, and risk classification.

### Try the deployed API

- [Backend root](https://retainiq-api-4dhf.onrender.com)
- [Health check](https://retainiq-api-4dhf.onrender.com/health)
- [Interactive API documentation](https://retainiq-api-4dhf.onrender.com/docs)
- [OpenAPI specification](https://retainiq-api-4dhf.onrender.com/openapi.json)

A successful health check confirms only what that endpoint tests. It does not verify database writes or the quality of individual predictions.

---

## Database and Prediction History

PostgreSQL on Neon stores individual prediction records so users can review earlier activity.

| Stored field | Purpose |
|---|---|
| Prediction identifier | Uniquely identify each record |
| Predicted outcome | Record the model's prediction |
| Churn probability | Record the estimated probability |
| Risk classification | Record the High or Low risk label |
| Model information | Record which model produced the result |
| Customer input features | Record the submitted customer attributes |
| Timestamp | Record when the prediction was made |

The history endpoint returns these records with `limit` and `offset` pagination. Bulk predictions are not currently stored as individual history records, and historical analytics come from separate datasets, not from stored predictions.

Customer records are sensitive business data. Having a database does not by itself establish compliance with data protection requirements, and access controls, retention, and logging should be designed with privacy in mind before real customer data is used.

---

## Project Structure

```text
Customer-Retention-Analytics/
├── backend/
│   ├── app/
│   │   ├── main.py                    # FastAPI application and endpoints
│   │   ├── database.py                # Database connection and models
│   │   └── ...
│   ├── retainiq_artifacts/
│   │   ├── model_comparison.csv       # Model comparison results
│   │   ├── model_metadata.json        # Model metadata and threshold
│   │   └── retainiq_model.joblib      # Trained model pipeline
│   ├── requirements.txt
│   └── Dockerfile                     # Backend container image
├── docs/                              # Screenshots used in this README
├── telecom_demographics.csv           # Historical analytics data
├── telecom_usage.csv                  # Historical analytics data
├── feature_audit.py                   # Feature audit script
├── inspect_data.py                    # Data inspection script
├── notebook.py                        # Model development workflow
├── .dockerignore
├── .gitignore
├── LICENSE
└── README.md
```

Your local `.env` file holds real credentials and must stay out of Git.

---

## Getting Started

### Prerequisites

- Python 3.11 or a compatible version
- Git
- A PostgreSQL database or a Neon PostgreSQL connection
- Node.js and npm, only if you run the frontend locally
- Docker, optionally

Running the backend locally does not start the hosted frontend.

### 1. Clone the repository

```bash
git clone https://github.com/Rbolarinwa-DS/Customer-Retention-Analytics.git
cd Customer-Retention-Analytics
```

### 2. Create a virtual environment

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS or Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
cd backend
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the `backend` directory:

```dotenv
DATABASE_URL=your_postgresql_connection_string
```

This is a placeholder, not a working credential.

### 5. Apply database migrations

If your setup manages the schema with Alembic, apply the migrations:

```bash
alembic upgrade head
```

### 6. Start the backend

From the `backend` directory:

```bash
python -m uvicorn app.main:app --reload
```

The backend runs locally at:

- API root: `http://127.0.0.1:8000/`
- Health check: `http://127.0.0.1:8000/health`
- Interactive docs: `http://127.0.0.1:8000/docs`

If startup fails, check the error message, environment variables, dependency versions, and database connection.

### 7. Run the frontend locally (optional)

The frontend is a separate React and Vite application that reads the backend address from `VITE_API_BASE_URL`.

```bash
npm install
npm run dev
```

---

## Environment Variables

| Variable | Where | Purpose |
|---|---|---|
| `DATABASE_URL` | Backend | Connection string for the PostgreSQL database |
| `VITE_API_BASE_URL` | Frontend | Base URL of the backend API |

Frontend configuration for production and local development:

```dotenv
# Production
VITE_API_BASE_URL=https://retainiq-api-4dhf.onrender.com

# Local development
VITE_API_BASE_URL=http://127.0.0.1:8000
```

The frontend and backend can be deployed independently, as long as the API URL and CORS configuration match.

### Security practices

- Never commit real passwords, connection strings, or secret environment variables
- Keep `.env` in `.gitignore`
- Use separate credentials for local development and production
- Store production secrets in the hosting provider's environment settings
- Don't log secrets or full connection strings
- Rotate any credential that has been exposed

---

## Running with Docker

The repository includes a `Dockerfile` for the backend in the `backend` folder.

```bash
docker build -t retainiq-api ./backend
docker run --env-file backend/.env -e PORT=8000 -p 8000:8000 retainiq-api
```

The API is then available at `http://localhost:8000`. The application is configured to use the port assigned by the platform, so the `PORT` variable sets it locally. If you use an external database such as Neon, `DATABASE_URL` in your `.env` file must point to it.

---

## Testing

Because the platform has several components, confirming that the server starts is not enough. Priority areas:

- **Schema and input tests:** valid records are accepted, missing or misspelled fields are rejected, unknown category values are handled, and malformed numbers fail cleanly.
- **Model and threshold tests:** predictions are consistent for identical inputs, probabilities fall between 0 and 1, and records just above and just below the threshold receive the correct risk label.
- **Explainability tests:** `/explain` returns contributions for every feature and the top contributors match the full contribution list.
- **Recommendation rule tests:** each rule fires for the conditions it describes (such as month-to-month contract or no technical support) and does not fire otherwise.
- **Bulk prediction tests:** CSVs with missing columns, extra columns, empty rows, and very large files are handled safely, and the output CSV preserves the original data.
- **API and database tests:** `/history` pagination, behaviour when the database is unavailable, and error responses that don't expose secrets.

Records near the decision threshold and customers with unusual input combinations are the most useful edge cases.

```bash
python -m pytest -v
```

Passing tests show only that the tested behaviour works. They do not establish that the model will perform well on a different company's customers.

---

## Scope, Limitations, and Responsible Use

RetainIQ is a **decision-support platform for telecommunications customer retention**, not a universal business prediction system.

- **Telecommunications only:** The model is trained on telecommunications customer data and expects 19 specific features. It is not designed for arbitrary business datasets, and predictions on unrelated industries or incompatible data may be unreliable.
- **Probabilities, not guarantees:** A prediction is an estimated probability. It does not guarantee that a customer will churn or stay.
- **False alarms are expected:** With a precision of about 54%, a considerable share of high-risk customers will not churn. Retention offers should be chosen with that cost in mind.
- **Explanations are not causes:** SHAP describes how features influenced the model's output. It does not prove that a feature causes a customer to leave.
- **Rule-based recommendations:** Recommendations come from predefined business rules, not from a separately trained recommendation model, and they do not guarantee retention.
- **Data quality and representativeness:** Predictions depend on how well the training data reflects the customers being scored. A prediction made from vague or incomplete customer details is less reliable than one made from a full record.
- **Bulk prediction is limited:** It returns prediction results only, with no per-customer SHAP explanations or recommendations, and it does not save uploaded records to history.
- **Separate data sources:** The analytics dashboard uses historical datasets and is independent of the live prediction history.
- **Privacy and access control:** Customer data can be sensitive. Authentication and role-based access control are not yet implemented, so real customer data should not be used with this deployment.

---

## Current Project Status

| Area | Status |
|---|---|
| Web frontend | Deployed on Lovable |
| Python API | Deployed on Render |
| Churn model | Logistic Regression pipeline (scikit-learn) |
| Individual prediction | Implemented |
| Bulk CSV prediction | Implemented |
| SHAP explainability | Implemented |
| Rule-based retention recommendations | Implemented |
| Historical analytics | Implemented |
| Prediction history | Neon PostgreSQL |
| Containerization | Dockerfile included |
| Authentication and access control | Not yet implemented |
| Production readiness for real customer data | Not claimed |

This table describes the documented state of the project, not a live check of every service.

---

## Future Improvements

1. **Model benchmarking:** Compare against additional algorithms such as XGBoost, tune hyperparameters, and improve probability calibration.
2. **Model monitoring:** Track performance and data drift over time, and add automated retraining pipelines.
3. **Bulk intelligence:** Extend bulk workflows to include explainability and retention recommendations.
4. **Better prioritisation:** Improve ranking of retention strategies by expected impact and cost.
5. **Customer segmentation and time-based analysis:** Group customers by behaviour and study how churn changes over time.
6. **Authentication and access control:** Add user accounts and role-based permissions before handling real customer data.
7. **Reporting:** Add richer business-intelligence views and exports.
8. **System integration:** Connect to real telecommunications customer-management systems.

---

## Author

**Built by Bolarinwa Abdulrahman Ayodeji (Rbolarinwa-DS)**, a Computer Science student exploring machine learning, explainable AI, backend development, and practical data applications.

- GitHub: [@Rbolarinwa-DS](https://github.com/Rbolarinwa-DS)
- Repository: [Customer-Retention-Analytics](https://github.com/Rbolarinwa-DS/Customer-Retention-Analytics)
- Live project: [RetainIQ](https://retain-i.lovable.app/)

---

## Disclaimer

RetainIQ is an analytical and decision-support platform developed for telecommunications customer-retention use cases. It is not a universal business prediction system, and its model is trained on telecommunications customer data.

The platform does not guarantee that a customer will churn or remain subscribed. Predictions, explanations, and recommendations should be interpreted alongside business knowledge and additional customer information.

---

<p align="center">
  <strong>RetainIQ</strong><br />
  Turning telecommunications customer data into predictive retention intelligence.
</p>