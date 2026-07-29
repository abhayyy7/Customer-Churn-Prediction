# src/models/train.py
# Splits data, trains the model, evaluates it, and saves artifacts.

import os
import pickle
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report


def split_data(df):
    if 'Churn Value' not in df.columns:
        print("ERROR: 'Churn Value' column not found. Check feature engineering step.")
        return None, None, None, None

    X = df.drop('Churn Value', axis=1)
    y = df['Churn Value']

    # stratify=y keeps the same churn ratio in both train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"✓ Split data — Train: {len(X_train)} | Test: {len(X_test)}")
    return X_train, X_test, y_train, y_test


def build_model():
    # Pipeline bundles scaler + model so prediction always applies same transforms
    model = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', LogisticRegression(
            max_iter=1000,
            random_state=42,
            class_weight='balanced',   # handles class imbalance (fewer churners)
            solver='lbfgs'
        ))
    ])
    return model


def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n✓ Test Accuracy: {acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Not Churn", "Churn"]))


def save_artifacts(model, X_train):
    os.makedirs("models", exist_ok=True)

    # Save trained model
    with open("models/churn_model.pkl", "wb") as f:
        pickle.dump(model, f)
    print("✓ Model saved → models/churn_model.pkl")

    # Save column list so the app can align user inputs with training features
    with open("models/training_columns.pkl", "wb") as f:
        pickle.dump(list(X_train.columns), f)
    print("✓ Training columns saved → models/training_columns.pkl")


def train_pipeline(df):
    print("\n[Training]")
    X_train, X_test, y_train, y_test = split_data(df)

    if X_train is None:
        return None

    model = build_model()
    model.fit(X_train, y_train)
    print("✓ Model trained")

    evaluate_model(model, X_test, y_test)
    save_artifacts(model, X_train)

    return model
