"""
Data Processing Module
Handles synthetic data generation and feature engineering for the 
Credit Risk Assessment model.
"""

import pandas as pd
import numpy as np

def generate_synthetic_customer_data(n_customers: int = 1000) -> pd.DataFrame:
    """
    Generates synthetic customer data for model training and testing.
    
    Returns:
        pd.DataFrame: Synthetic dataset with customer profiles and default flags.
    """
    np.random.seed(42)

    # Generate base features
    age = np.random.normal(loc=40, scale=10, size=n_customers).clip(18, 70).astype(int)
    annual_income = np.random.normal(loc=50000, scale=20000, size=n_customers).clip(min=15000)
    loan_amount = np.random.normal(loc=15000, scale=10000, size=n_customers).clip(1000, 50000)
    credit_score = np.random.normal(loc=680, scale=60, size=n_customers).clip(300, 850).astype(int)
    employment_years = (np.random.rand(n_customers) * (age - 18)).astype(int)

    data = {
        "id": range(1, n_customers + 1),
        "age": age,
        "annual_income": np.round(annual_income, 2),
        "loan_amount": np.round(loan_amount, 2),
        "credit_score": credit_score,
        "employment_years": employment_years
    }
    
    df = pd.DataFrame(data)
    
    # Simulate risk (Business logic simulator)
    dti_ratio = df["loan_amount"] / df["annual_income"]
    bad_credit_penalty = (850 - df["credit_score"]) / 100

    risk_score = (
        -5.5 
        + (3.5 * dti_ratio) 
        + (1.5 * bad_credit_penalty) 
        - (0.05 * df["employment_years"]) 
        + np.random.normal(0, 1.0, n_customers)
    )
    
    # Calculate churn (default) probability via Sigmoid function
    default_probability = 1 / (1 + np.exp(-risk_score))
    
    # Assign target label
    df["churn"] = (np.random.rand(n_customers) < default_probability).astype(int)
    
    return df


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans data and engineers features for the predictive model.
    
    Args:
        df (pd.DataFrame): Raw customer data.
        
    Returns:
        pd.DataFrame: Processed dataframe ready for model consumption.
    """
    processed_df = df.copy()
    
    # Feature Engineering
    processed_df["debt_to_income_ratio"] = np.round(
        processed_df["loan_amount"] / processed_df["annual_income"], 2
    )
    
    # Feature selection
    feature_columns = [
        "age", 
        "annual_income", 
        "loan_amount", 
        "credit_score", 
        "employment_years", 
        "debt_to_income_ratio", 
        "churn"
    ]
    
    return processed_df[feature_columns]
