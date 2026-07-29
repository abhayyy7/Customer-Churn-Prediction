# src/data/load_data.py
# Loads the CSV file and does basic sanity checks on columns.

import os
import pandas as pd


DATA_PATH = "data/Telco_customer_churn.csv"

EXPECTED_COLUMNS = [
    'CustomerID', 'Gender', 'Senior Citizen', 'Partner', 'Dependents',
    'Tenure Months', 'Phone Service', 'Multiple Lines', 'Internet Service',
    'Online Security', 'Online Backup', 'Device Protection', 'Tech Support',
    'Streaming TV', 'Streaming Movies', 'Contract', 'Paperless Billing',
    'Payment Method', 'Monthly Charges', 'Total Charges', 'Churn Value'
]


def load_data():
    if not os.path.exists(DATA_PATH):
        print(f"ERROR: File not found → {DATA_PATH}")
        print("Make sure Telco_customer_churn.csv is in the data/ folder.")
        return None

    df = pd.read_csv(DATA_PATH)
    print(f"✓ Data loaded — shape: {df.shape}")
    return df


def validate_data(df):
    missing = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing:
        print(f"Warning: Missing expected columns: {missing}")
    else:
        print(f"✓ All expected columns present. Records: {len(df)}")


def load_and_validate():
    df = load_data()
    if df is not None:
        validate_data(df)
    return df
