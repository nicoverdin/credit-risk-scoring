"""
Training Orchestrator
Main entry point to execute the model training pipeline.
"""

import os
import logging
from src.train import train_risk_model

# --- Configuration ---
# Using raw strings or Path objects is safer for file paths
DATA_DIR = "data/02_processed"
MODEL_DIR = "models"
TRAINING_DATA_PATH = os.path.join(DATA_DIR, "training_customers.csv")
MODEL_OUTPUT_PATH = os.path.join(MODEL_DIR, "churn_model.joblib")

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

def main():
    """Main execution function to launch the training pipeline."""
    # Ensure directories exist
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    logger.info("Initializing training pipeline...")
    
    # Check if data exists before training
    if not os.path.exists(TRAINING_DATA_PATH):
        logger.error(f"Training data not found at {TRAINING_DATA_PATH}")
        return

    # Execute training
    try:
        train_risk_model(TRAINING_DATA_PATH, MODEL_OUTPUT_PATH)
        logger.info("Training pipeline completed successfully.")
    except Exception as e:
        logger.error(f"An error occurred during training: {e}")

if __name__ == "__main__":
    main()