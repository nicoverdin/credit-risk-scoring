"""
Credit Risk Prediction API
Exposes the predictive model via REST endpoints for loan risk evaluation.
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pandas as pd
import joblib
import os
import logging

# Setup basic logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Constants
MODEL_PATH = "models/churn_model.joblib"
DEFAULT_THRESHOLD = 0.30

app = FastAPI(
    title="Credit Risk Prediction API",
    description="Microservice to evaluate loan risk using XGBoost predictive models.",
    version="1.0.0"
)

# Load model pipeline
if not os.path.exists(MODEL_PATH):
    logger.error(f"Model file not found at: {MODEL_PATH}")
    raise RuntimeError("Model file missing. Please ensure the model is trained and saved.")

model_pipeline = joblib.load(MODEL_PATH)

class CustomerProfile(BaseModel):
    """Schema for incoming customer loan request data."""
    age: int = Field(..., ge=18, le=100, description="Age of the client")
    annual_income: float = Field(..., gt=0, description="Annual income in USD")
    loan_amount: float = Field(..., gt=0, description="Requested loan amount")
    credit_score: int = Field(..., ge=300, le=850, description="Client credit score")
    employment_years: int = Field(..., ge=0, description="Years in current employment")

@app.post("/predict", status_code=200)
def predict_risk(customer: CustomerProfile):
    """
    Evaluates loan risk based on customer profile.
    Returns: Decision (approved/rejected) and default probability.
    """
    try:
        # Convert Pydantic model to dictionary
        data = customer.model_dump()
        
        # Feature Engineering (must match training pipeline features)
        data["debt_to_income_ratio"] = round(data["loan_amount"] / data["annual_income"], 2)
        
        # Prepare DataFrame for inference
        input_df = pd.DataFrame([data])
        
        # Model inference: extract probability of default (class 1)
        # Assuming index [0][1] is the probability of the 'bad' class
        prediction_proba = float(model_pipeline.predict_proba(input_df)[0][1])
        
        # Business Logic
        decision = "rejected" if prediction_proba >= DEFAULT_THRESHOLD else "approved"
        
        return {
            "decision": decision,
            "default_probability": prediction_proba,
            "status": "success"
        }
    
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error during inference")
