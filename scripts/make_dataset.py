"""
Data Orchestration Module
Generates synthetic customer data and applies feature engineering 
pipelines to prepare the training set.
"""

import os
import logging
from src.data import generate_synthetic_customer_data, prepare_features

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# --- Configuration ---
RAW_DATA_DIR = "data/01_raw"
PROCESSED_DATA_DIR = "data/02_processed"
RAW_DATA_PATH = os.path.join(RAW_DATA_DIR, "historical_customers.csv")
PROCESSED_DATA_PATH = os.path.join(PROCESSED_DATA_DIR, "training_customers.csv")

def main():
    """Main execution to process the data pipeline."""
    # Ensure directories exist
    os.makedirs(RAW_DATA_DIR, exist_ok=True)
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    
    # 1. Generate raw data
    logger.info("Generating synthetic customer data...")
    raw_df = generate_synthetic_customer_data(n_customers=5000)
    raw_df.to_csv(RAW_DATA_PATH, index=False)
    logger.info(f"Raw data saved to {RAW_DATA_PATH}")

    # 2. Apply feature engineering
    logger.info("Applying feature engineering...")
    processed_df = prepare_features(raw_df)
    processed_df.to_csv(PROCESSED_DATA_PATH, index=False)
    logger.info(f"Processed training data saved to {PROCESSED_DATA_PATH}")

if __name__ == "__main__":
    main()
