
import numpy as np
import shap
import io
import json
from pathlib import Path

import joblib
import pandas as pd

from sqlalchemy import select, desc
from sqlalchemy.exc import SQLAlchemyError

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.database import Base, engine, SessionLocal
from app.models import PredictionHistory


# ============================================================
# PATHS AND MODEL LOADING
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = BASE_DIR / "retainiq_artifacts"

MODEL_PATH = ARTIFACT_DIR / "retainiq_model.joblib"
METADATA_PATH = ARTIFACT_DIR / "model_metadata.json"

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not METADATA_PATH.exists():
    raise FileNotFoundError(f"Metadata not found: {METADATA_PATH}")

model = joblib.load(MODEL_PATH)

with open(METADATA_PATH, "r", encoding="utf-8") as file:
    metadata = json.load(file)

FEATURES = metadata["input_features"]
THRESHOLD = float(metadata["threshold"])
POSITIVE_CLASS = metadata["positive_class"]


# Validate model and metadata compatibility
if list(model.feature_names_in_) != FEATURES:
    raise RuntimeError("Model features do not match metadata.")

if POSITIVE_CLASS not in model.classes_:
    raise RuntimeError("Positive class is missing from the model.")


# ============================================================
# SHAP MODEL EXPLAINABILITY
# ============================================================

PREPROCESSOR = model.named_steps["preprocessor"]
CLASSIFIER = model.named_steps["model"]

TRANSFORMED_FEATURE_NAMES = list(
    PREPROCESSOR.get_feature_names_out()
)

SHAP_BACKGROUND = np.zeros(
    (1, len(TRANSFORMED_FEATURE_NAMES))
)

SHAP_EXPLAINER = shap.LinearExplainer(
    CLASSIFIER,
    SHAP_BACKGROUND,
    feature_perturbation="interventional",
)


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="RetainIQ API",
    description="Customer Retention Intelligence Platform",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# DATABASE INITIALIZATION
# ============================================================

@app.on_event("startup")
def initialize_database():
    """Create database tables if they do not already exist."""
    Base.metadata.create_all(bind=engine)


# ============================================================
# REQUEST SCHEMA
# ============================================================

class CustomerInput(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float

    class Config:
        extra = "forbid"


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def get_churn_probability(input_df: pd.DataFrame) -> list:
    """Return churn probabilities for customer records."""

    probabilities = model.predict_proba(input_df)

    positive_index = list(model.classes_).index(POSITIVE_CLASS)

    return probabilities[:, positive_index]


def get_prediction_label(prediction: int) -> str:
    return "Churn" if prediction == 1 else "No Churn"


def get_risk_level(prediction: int) -> str:
    return "High" if prediction == 1 else "Low"


# ============================================================
# ROOT ENDPOINT
# ============================================================

@app.get("/")
def root():
    return {
        "application": "RetainIQ",
        "description": "Customer Retention Intelligence Platform",
        "status": "running",
        "version": "1.0.0",
    }


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "service": "retainiq-api",
        "model_loaded": True,
        "model_name": metadata["model_name"],
    }


# ============================================================
# SINGLE CUSTOMER PREDICTION
# ============================================================

@app.post("/predict")
def predict_churn(customer: CustomerInput):

    db = SessionLocal()

    try:
        customer_data = customer.model_dump()

        input_df = pd.DataFrame(
            [customer_data],
            columns=FEATURES,
        )

        churn_probabilities = get_churn_probability(input_df)

        churn_probability = float(churn_probabilities[0])

        prediction = int(churn_probability >= THRESHOLD)

        prediction_label = get_prediction_label(prediction)
        risk_level = get_risk_level(prediction)

        # Create prediction history record
        history_record = PredictionHistory(
            customer_features=customer_data,
            prediction=prediction,
            prediction_label=prediction_label,
            churn_probability=round(churn_probability, 6),
            risk_level=risk_level,
            threshold=THRESHOLD,
            model_name=metadata["model_name"],
        )

        # Save record to Neon PostgreSQL
        db.add(history_record)
        db.commit()
        db.refresh(history_record)

        return {
            "prediction": prediction,
            "prediction_label": prediction_label,
            "churn_probability": round(churn_probability, 6),
            "risk_level": risk_level,
            "threshold": THRESHOLD,
            "model": metadata["model_name"],
            "history_id": history_record.id,
            "history_saved": True,
        }

    except SQLAlchemyError:
        db.rollback()

        raise HTTPException(
            status_code=503,
            detail="Prediction generated, but saving to the database failed.",
        )

    except HTTPException:
        db.rollback()
        raise

    except Exception as error:
        db.rollback()

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}",
        )

    finally:
        db.close()


# ============================================================
# PREDICTION HISTORY
# ============================================================

@app.get("/history")
def get_prediction_history(limit: int = 20, offset: int = 0):

    if limit < 1 or limit > 100:
        raise HTTPException(
            status_code=400,
            detail="Limit must be between 1 and 100.",
        )

    if offset < 0:
        raise HTTPException(
            status_code=400,
            detail="Offset cannot be negative.",
        )

    db = SessionLocal()

    try:
        total = db.query(PredictionHistory).count()

        records = db.scalars(
            select(PredictionHistory)
            .order_by(desc(PredictionHistory.created_at))
            .offset(offset)
            .limit(limit)
        ).all()

        return {
            "status": "success",
            "total_records": total,
            "limit": limit,
            "offset": offset,
            "history": [
                {
                    "id": record.id,
                    "prediction": record.prediction,
                    "prediction_label": record.prediction_label,
                    "churn_probability": record.churn_probability,
                    "risk_level": record.risk_level,
                    "threshold": record.threshold,
                    "model": record.model_name,
                    "customer_features": record.customer_features,
                    "created_at": (
                        record.created_at.isoformat()
                        if record.created_at else None
                    ),
                }
                for record in records
            ],
        }

    except SQLAlchemyError:
        raise HTTPException(
            status_code=503,
            detail="Could not retrieve prediction history.",
        )

    finally:
        db.close()


# ============================================================
# BULK CUSTOMER PREDICTION
# ============================================================

@app.post("/predict/bulk")
async def predict_bulk(file: UploadFile = File(...)):

    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a CSV file.",
        )

    try:
        contents = await file.read()

        if not contents:
            raise HTTPException(
                status_code=400,
                detail="The uploaded file is empty.",
            )

        df = pd.read_csv(io.BytesIO(contents))

        if df.empty:
            raise HTTPException(
                status_code=400,
                detail="The CSV contains no customer records.",
            )

        missing_features = [
            feature for feature in FEATURES
            if feature not in df.columns
        ]

        if missing_features:
            raise HTTPException(
                status_code=422,
                detail={
                    "message": "Required customer features are missing.",
                    "missing_features": missing_features,
                },
            )

        model_input = df[FEATURES].copy()

        for feature in metadata["numeric_features"]:
            model_input[feature] = pd.to_numeric(
                model_input[feature],
                errors="coerce",
            )

        churn_probabilities = get_churn_probability(model_input)

        predictions = (
            churn_probabilities >= THRESHOLD
        ).astype(int)

        results = df.copy()

        results["churn_probability"] = churn_probabilities.round(6)
        results["prediction"] = predictions

        results["prediction_label"] = [
            get_prediction_label(int(value))
            for value in predictions
        ]

        results["risk_level"] = [
            get_risk_level(int(value))
            for value in predictions
        ]

        output = io.StringIO()
        results.to_csv(output, index=False)
        output.seek(0)

        return StreamingResponse(
            iter([output.getvalue()]),
            media_type="text/csv",
            headers={
                "Content-Disposition":
                    'attachment; filename="retainiq_predictions.csv"'
            },
        )

    except HTTPException:
        raise

    except pd.errors.EmptyDataError:
        raise HTTPException(
            status_code=400,
            detail="The uploaded CSV has no readable columns.",
        )

    except pd.errors.ParserError:
        raise HTTPException(
            status_code=400,
            detail="The uploaded CSV could not be parsed.",
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Bulk prediction failed: {str(error)}",
        )


# ============================================================
# CUSTOMER ANALYTICS
# ============================================================

@app.get("/analytics")
def get_customer_analytics():

    demographics_path = BASE_DIR.parent / "telecom_demographics.csv"
    usage_path = BASE_DIR.parent / "telecom_usage.csv"

    try:
        if not demographics_path.exists():
            raise HTTPException(
                status_code=404,
                detail="Customer demographics dataset not found.",
            )

        if not usage_path.exists():
            raise HTTPException(
                status_code=404,
                detail="Customer usage dataset not found.",
            )

        demographics = pd.read_csv(demographics_path)
        usage = pd.read_csv(usage_path)

        required_demographics = [
            "customer_id",
            "telecom_partner",
            "gender",
            "age",
            "state",
            "city",
            "estimated_salary",
        ]

        required_usage = [
            "customer_id",
            "calls_made",
            "sms_sent",
            "data_used",
            "churn",
        ]

        missing_demographics = [
            col for col in required_demographics
            if col not in demographics.columns
        ]

        missing_usage = [
            col for col in required_usage
            if col not in usage.columns
        ]

        if missing_demographics or missing_usage:
            raise HTTPException(
                status_code=422,
                detail={
                    "missing_demographics_columns": missing_demographics,
                    "missing_usage_columns": missing_usage,
                },
            )

        if demographics["customer_id"].duplicated().any():
            raise HTTPException(
                status_code=422,
                detail="Duplicate customer IDs found in demographics dataset.",
            )

        if usage["customer_id"].duplicated().any():
            raise HTTPException(
                status_code=422,
                detail="Duplicate customer IDs found in usage dataset.",
            )

        customers = demographics.merge(
            usage,
            on="customer_id",
            how="inner",
            validate="one_to_one",
        )

        if customers.empty:
            raise HTTPException(
                status_code=422,
                detail="No matching customers found between the datasets.",
            )

        customers["churn"] = pd.to_numeric(
            customers["churn"],
            errors="coerce",
        )

        if customers["churn"].isna().any():
            raise HTTPException(
                status_code=422,
                detail="Invalid or missing churn values found.",
            )

        if not customers["churn"].isin([0, 1]).all():
            raise HTTPException(
                status_code=422,
                detail="Churn values must be either 0 or 1.",
            )

        total_customers = int(len(customers))

        churned_customers = int(
            (customers["churn"] == 1).sum()
        )

        retained_customers = int(
            (customers["churn"] == 0).sum()
        )

        churn_rate = churned_customers / total_customers * 100
        retention_rate = retained_customers / total_customers * 100

        partner_analytics = (
            customers.groupby("telecom_partner")
            .agg(
                total_customers=("customer_id", "count"),
                churned_customers=("churn", "sum"),
            )
            .reset_index()
        )

        partner_analytics["churn_rate"] = (
            partner_analytics["churned_customers"]
            / partner_analytics["total_customers"]
            * 100
        ).round(2)

        average_age = round(float(customers["age"].mean()), 2)
        average_salary = round(
            float(customers["estimated_salary"].mean()), 2
        )

        average_calls = round(
            float(customers["calls_made"].mean()), 2
        )

        average_sms = round(
            float(customers["sms_sent"].mean()), 2
        )

        average_data_usage = round(
            float(customers["data_used"].mean()), 2
        )

        return {
            "status": "success",
            "analytics_type": "historical_customer_analytics",
            "data_source": [
                "telecom_demographics.csv",
                "telecom_usage.csv",
            ],
            "total_customers": total_customers,
            "churned_customers": churned_customers,
            "retained_customers": retained_customers,
            "churn_rate": round(churn_rate, 2),
            "retention_rate": round(retention_rate, 2),
            "customer_demographics": {
                "average_age": average_age,
                "average_estimated_salary": average_salary,
            },
            "average_usage": {
                "calls_made": average_calls,
                "sms_sent": average_sms,
                "data_used": average_data_usage,
            },
            "partner_analytics": partner_analytics.to_dict(
                orient="records"
            ),
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Analytics generation failed: {str(error)}",
        )


# ============================================================
# CUSTOMER CHURN EXPLANATIONS
# ============================================================

@app.post("/explain")
def explain_churn(customer: CustomerInput):

    try:
        customer_data = customer.model_dump()

        input_df = pd.DataFrame(
            [customer_data],
            columns=FEATURES,
        )

        transformed = PREPROCESSOR.transform(input_df)

        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()

        shap_values = SHAP_EXPLAINER.shap_values(transformed)
        shap_values = np.asarray(shap_values)

        if shap_values.ndim == 3:
            positive_index = list(CLASSIFIER.classes_).index(
                POSITIVE_CLASS
            )
            shap_values = shap_values[0, :, positive_index]

        elif shap_values.ndim == 2:
            shap_values = shap_values[0]

        base_values = np.asarray(
            SHAP_EXPLAINER.expected_value
        ).reshape(-1)

        base_value = float(base_values[0])

        feature_contributions = []
        numeric_features = metadata["numeric_features"]

        for feature in FEATURES:

            if feature in numeric_features:
                matching_indices = [
                    i for i, name in enumerate(
                        TRANSFORMED_FEATURE_NAMES
                    )
                    if name == f"numeric__{feature}"
                ]

            else:
                prefix = f"categorical__{feature}_"

                matching_indices = [
                    i for i, name in enumerate(
                        TRANSFORMED_FEATURE_NAMES
                    )
                    if name.startswith(prefix)
                ]

            contribution = float(
                sum(
                    shap_values[index]
                    for index in matching_indices
                )
            )

            feature_contributions.append({
                "feature": feature,
                "contribution_log_odds": round(
                    contribution, 6
                ),
                "direction": (
                    "increases_churn"
                    if contribution > 0
                    else "reduces_churn"
                    if contribution < 0
                    else "neutral"
                ),
            })

        feature_contributions.sort(
            key=lambda item: abs(
                item["contribution_log_odds"]
            ),
            reverse=True,
        )

        churn_probability = float(
            model.predict_proba(input_df)[0][
                list(model.classes_).index(POSITIVE_CLASS)
            ]
        )

        prediction = int(churn_probability >= THRESHOLD)

        model_output = float(
            CLASSIFIER.decision_function(transformed)[0]
        )

        return {
            "status": "success",
            "customer_prediction": {
                "prediction": prediction,
                "prediction_label": get_prediction_label(prediction),
                "churn_probability": round(churn_probability, 6),
                "risk_level": get_risk_level(prediction),
                "threshold": THRESHOLD,
            },
            "explanation": {
                "method": "SHAP LinearExplainer",
                "baseline": "zero_vector_reference",
                "output_scale": "log_odds",
                "base_value": round(base_value, 6),
                "model_output": round(model_output, 6),
                "top_factors": feature_contributions[:8],
                "all_feature_contributions": feature_contributions,
            },
            "model": metadata["model_name"],
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"SHAP explanation failed: {str(error)}",
        )


# ============================================================
# RETENTION RECOMMENDATION ENGINE
# ============================================================

@app.post("/recommendations")
def generate_retention_recommendations(customer: CustomerInput):

    try:
        customer_data = customer.model_dump()

        explanation_result = explain_churn(customer)

        prediction_data = explanation_result["customer_prediction"]
        explanation_data = explanation_result["explanation"]

        recommendations = []

        def add_recommendation(priority, action, reason, trigger):
            recommendations.append({
                "priority": priority,
                "action": action,
                "reason": reason,
                "trigger": trigger,
            })

        if customer_data["Contract"] == "Month-to-month":
            add_recommendation(
                "High",
                "Offer a comparison of longer-term contract options.",
                "The customer currently has a month-to-month contract. "
                "Explain the available plans, costs and cancellation terms.",
                "Month-to-month contract",
            )

        if customer_data["tenure"] <= 12:
            add_recommendation(
                "High",
                "Schedule a customer onboarding and satisfaction check-in.",
                "The customer has been with the company for 12 months or less. "
                "Check whether setup, service quality and expectations are satisfactory.",
                "Customer tenure of 12 months or less",
            )

        if (
            customer_data["InternetService"] != "No"
            and customer_data["TechSupport"] == "No"
        ):
            add_recommendation(
                "Medium",
                "Offer a proactive technical-support check-in.",
                "The customer has internet service but does not subscribe "
                "to technical support. Ask whether they have unresolved service issues.",
                "No technical support subscription",
            )

        if (
            customer_data["InternetService"] != "No"
            and customer_data["OnlineSecurity"] == "No"
        ):
            add_recommendation(
                "Medium",
                "Explain available online security options.",
                "The customer does not currently subscribe to online security. "
                "Explain the available options and assess whether they are relevant.",
                "No online security subscription",
            )

        if customer_data["PaymentMethod"] == "Electronic check":
            add_recommendation(
                "Medium",
                "Offer convenient alternative payment options.",
                "The customer currently uses electronic check. "
                "Ask whether billing convenience is an issue and explain available alternatives.",
                "Electronic check payment method",
            )

        if not recommendations:
            add_recommendation(
                "Low",
                "Schedule a routine customer satisfaction check-in.",
                "No specific retention rule was triggered. "
                "Maintain engagement and ask about the customer's experience.",
                "General customer engagement",
            )

        increasing_signals = [
            item for item in explanation_data["all_feature_contributions"]
            if item["contribution_log_odds"] > 0
        ]

        increasing_signals.sort(
            key=lambda item: item["contribution_log_odds"],
            reverse=True,
        )

        return {
            "status": "success",
            "customer_prediction": prediction_data,
            "recommendation_count": len(recommendations),
            "recommendations": recommendations,
            "model_signals_increasing_churn": increasing_signals[:5],
            "recommendation_method": "Rule-based retention recommendations",
            "important_note": (
                "Recommendations are operational suggestions, not guarantees. "
                "SHAP signals describe model contributions and do not establish causation."
            ),
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Recommendation generation failed: {str(error)}",
        )
