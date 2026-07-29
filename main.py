# main.py
# Run this file to train the model: python main.py

import os
import sys

# Make sure imports work from root directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data.load_data import load_and_validate
from src.data.preprocess_data import preprocess_data
from src.features.feature_engineering import feature_engineering
from src.models.train import train_pipeline


def clear_old_models():
    """Delete old .pkl files before retraining to avoid sklearn version conflicts."""
    files_to_clear = ["models/churn_model.pkl", "models/training_columns.pkl"]
    for f in files_to_clear:
        if os.path.exists(f):
            os.remove(f)
            print(f"Removed old model: {f}")


def main():
    print("=" * 50)
    print("Customer Churn Prediction Pipeline")
    print("=" * 50)

    # Remove stale models first
    clear_old_models()

    # Step 1: Load data
    df = load_and_validate()
    if df is None:
        print("Failed to load data. Check data/Telco_customer_churn.csv exists.")
        return

    # Step 2: Clean the data
    df = preprocess_data(df)

    # Step 3: Engineer features and encode
    df = feature_engineering(df)

    # Step 4: Train and save model
    model = train_pipeline(df)

    if model:
        print("\n✓ Pipeline done! Model saved to models/churn_model.pkl")
        print("  Now run: streamlit run app/app.py")


if __name__ == "__main__":
    main()
