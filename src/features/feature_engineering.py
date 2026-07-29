# src/features/feature_engineering.py
# Creates new features and encodes categorical variables for model training.

import pandas as pd


def create_features(df):
    # Avg monthly spend: useful signal since Total Charges alone correlates with tenure
    # Add 1 to avoid division by zero for brand-new customers
    df['Avg Monthly Charge'] = df['Total Charges'] / (df['Tenure Months'] + 1)

    # Long-term customer flag: 2+ years is a meaningful loyalty threshold
    df['Is Long Term Customer'] = (df['Tenure Months'] >= 24).astype(int)

    print("✓ New features: Avg Monthly Charge, Is Long Term Customer")
    return df


def drop_redundant_columns(df):
    # Churn Label is just the string version of Churn Value — keep only the numeric one
    cols_to_drop = ['Churn Label']
    cols_present = [c for c in cols_to_drop if c in df.columns]
    if cols_present:
        df = df.drop(columns=cols_present)
        print(f"✓ Dropped redundant columns: {cols_present}")
    return df


def encode_features(df):
    # One-hot encode all string/object columns
    # drop_first=True avoids multicollinearity (dummy variable trap)
    df = pd.get_dummies(df, drop_first=True)
    print(f"✓ Encoded categorical features — final shape: {df.shape}")
    return df


def feature_engineering(df):
    print("\n[Feature Engineering]")
    df = create_features(df)
    df = drop_redundant_columns(df)
    df = encode_features(df)
    return df
