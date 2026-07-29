# app/app.py
# Streamlit web app for interactive customer churn prediction.
# Run with: streamlit run app/app.py

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pickle
import pandas as pd
import streamlit as st


# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(page_title="Churn Predictor", page_icon="📉", layout="centered")

st.title("📉 Customer Churn Prediction")
st.write("Fill in the customer details and click **Predict** to see the churn risk.")


# ── Load Model & Columns ─────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    path = "models/churn_model.pkl"
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_training_columns():
    path = "models/training_columns.pkl"
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


model = load_model()
training_columns = load_training_columns()

if model is None:
    st.error("⚠️ Model not found. Please run `python main.py` first to train the model.")
    st.stop()


# ── Input Form ───────────────────────────────────────────────────────────────
st.subheader("Customer Information")

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Male", "Female"])
    senior = st.selectbox("Senior Citizen", ["No", "Yes"])
    partner = st.selectbox("Partner", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["Yes", "No"])
    tenure = st.slider("Tenure (Months)", 0, 72, 12)
    monthly_charges = st.number_input("Monthly Charges ($)", 0.0, 200.0, 65.0)
    total_charges = st.number_input("Total Charges ($)", 0.0, 10000.0, 780.0)

with col2:
    phone_service = st.selectbox("Phone Service", ["Yes", "No"])
    multiple_lines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
    internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    online_security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
    online_backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
    device_protection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
    tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])

st.subheader("Service & Billing")
col3, col4 = st.columns(2)

with col3:
    streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
    streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])

with col4:
    paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
    payment_method = st.selectbox(
        "Payment Method",
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
    )


# ── Predict ───────────────────────────────────────────────────────────────────
if st.button("Predict Churn Risk", type="primary"):

    # Build input dict matching training data structure (before preprocessing)
    input_dict = {
        'Gender': gender,
        'Senior Citizen': 1 if senior == "Yes" else 0,
        'Partner': partner,
        'Dependents': dependents,
        'Tenure Months': tenure,
        'Phone Service': phone_service,
        'Multiple Lines': multiple_lines,
        'Internet Service': internet_service,
        'Online Security': online_security,
        'Online Backup': online_backup,
        'Device Protection': device_protection,
        'Tech Support': tech_support,
        'Streaming TV': streaming_tv,
        'Streaming Movies': streaming_movies,
        'Contract': contract,
        'Paperless Billing': paperless,
        'Payment Method': payment_method,
        'Monthly Charges': monthly_charges,
        'Total Charges': total_charges,
    }

    input_df = pd.DataFrame([input_dict])

    # Apply the same engineered features as training
    input_df['Avg Monthly Charge'] = input_df['Total Charges'] / (input_df['Tenure Months'] + 1)
    input_df['Is Long Term Customer'] = (input_df['Tenure Months'] >= 24).astype(int)

    # One-hot encode to match training
    input_encoded = pd.get_dummies(input_df, drop_first=True)

    # Align columns: add any missing cols as 0, drop any extra cols
    if training_columns is not None:
        for col in training_columns:
            if col not in input_encoded.columns:
                input_encoded[col] = 0
        input_encoded = input_encoded[training_columns]

    # Run prediction
    prediction = model.predict(input_encoded)[0]
    probability = model.predict_proba(input_encoded)[0][1]

    # Show result
    st.divider()
    st.subheader("Prediction Result")

    if prediction == 1:
        st.error(f"⚠️ This customer is **likely to churn** — Probability: **{probability:.1%}**")
    else:
        st.success(f"✅ This customer is **not likely to churn** — Probability: **{probability:.1%}**")

    st.progress(float(probability))
    st.caption(f"Churn probability score: {probability:.4f}")
