from sqlalchemy import Column, Integer, String, Float, DateTime, func
from sqlalchemy.dialects.postgresql import JSONB

from app.database import Base


class PredictionHistory(Base):
    __tablename__ = "prediction_history"

    id = Column(Integer, primary_key=True, index=True)

    customer_features = Column(JSONB, nullable=False)

    prediction = Column(Integer, nullable=False)
    prediction_label = Column(String(30), nullable=False)

    churn_probability = Column(Float, nullable=False)
    risk_level = Column(String(20), nullable=False)

    threshold = Column(Float, nullable=False)
    model_name = Column(String(150), nullable=False)

    created_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )