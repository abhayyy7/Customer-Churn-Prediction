# src/data/preprocess_data.py
# Cleans and prepares the raw data before feature engineering.

import pandas as pd


def drop_columns(df):
    # Drop ID, location, and leakage-prone columns not useful for prediction
    columns_to_drop = [
        'CustomerID', 'Count', 'Country', 'State', 'City', 'Zip Code',
        'Lat Long', 'Latitude', 'Longitude',
        'Churn Reason', 'Churn Score', 'CLTV'
    ]
    cols_present = [c for c in columns_to_drop if c in df.columns]
    df = df.drop(columns=cols_present)
    print(f"✓ Dropped {len(cols_present)} unnecessary columns")
    return df


def fix_data_types(df):
    # Total Charges is stored as string because blank values exist in raw CSV
    df['Total Charges'] = pd.to_numeric(df['Total Charges'], errors='coerce')
    print("✓ Fixed data types (Total Charges → numeric)")
    return df


def handle_missing_values(df):
    before = len(df)
    # Rows with missing Total Charges are mostly new customers (tenure=0) — very few
    df = df.dropna(subset=['Total Charges']).reset_index(drop=True)
    dropped = before - len(df)
    print(f"✓ Removed {dropped} rows with missing values. Remaining: {len(df)}")
    return df


def preprocess_data(df):
    print("\n[Preprocessing]")
    df = drop_columns(df)
    df = fix_data_types(df)
    df = handle_missing_values(df)
    return df
