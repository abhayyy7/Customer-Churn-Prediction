# src/utils/helpers.py
# Shared utility functions for model saving/loading.

import os
import pickle


def save_model(model, path="models/churn_model.pkl"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)
    print(f"✓ Model saved → {path}")


def load_model(path="models/churn_model.pkl"):
    if not os.path.exists(path):
        print(f"Model not found at {path}. Run main.py first.")
        return None
    with open(path, "rb") as f:
        model = pickle.load(f)
    print("✓ Model loaded")
    return model


def load_training_columns(path="models/training_columns.pkl"):
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)
