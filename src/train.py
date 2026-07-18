"""
Model Training Module
Executes the training pipeline for the XGBoost risk model using 
GridSearchCV to optimize business-critical metrics.
"""

import pandas as pd
import joblib
import logging
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
from xgboost import XGBClassifier

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def train_risk_model(data_path: str, model_path: str) -> None:
    """
    Trains an XGBoost model, tunes hyperparameters, and persists the pipeline.
    
    Args:
        data_path (str): Path to the CSV dataset.
        model_path (str): Path to save the trained model (joblib).
    """
    logger.info(f"Loading data from {data_path}...")
    df = pd.read_csv(data_path)
    
    # Feature/Target split
    features = df.drop("churn", axis=1)
    target = df["churn"]
    
    X_train, X_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=42, stratify=target
    )

    # Handle class imbalance (Ratio of majority/minority class)
    value_counts = y_train.value_counts()
    imbalance_ratio = float(value_counts[0] / value_counts[1])
    
    # Define Pipeline
    pipeline = Pipeline(steps=[
        ("scaler", StandardScaler()),
        ("classifier", XGBClassifier(
            scale_pos_weight=imbalance_ratio,
            random_state=42,
            eval_metric="logloss"
        ))
    ])
    
    # Define Hyperparameter space
    param_grid = {
        "classifier__n_estimators": [100, 200],
        "classifier__max_depth": [3, 5, 7],
        "classifier__learning_rate": [0.01, 0.1]
    }
    
    # GridSearchCV optimizing for Recall (Business: minimize missed risky loans)
    logger.info("Starting hyperparameter tuning...")
    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=5,
        scoring="recall", 
        n_jobs=-1
    )
    
    grid_search.fit(X_train, y_train)
    
    best_model = grid_search.best_estimator_
    logger.info(f"Optimization complete. Best params: {grid_search.best_params_}")
    
    # Final Evaluation
    predictions = best_model.predict(X_test)
    logger.info("--- Evaluation Report ---\n" + classification_report(y_test, predictions))
    
    # Persist model
    joblib.dump(best_model, model_path)
    logger.info(f"Model successfully saved to: {model_path}")

if __name__ == "__main__":
    # Example execution (Adjust paths as needed)
    train_risk_model("data/customer_data.csv", "models/churn_model.joblib")
