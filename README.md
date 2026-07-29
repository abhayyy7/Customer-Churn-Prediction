# Customer Churn Prediction

A machine learning project to predict customer churn for a telecom company using the IBM Telco Customer Churn dataset. Built with Python, scikit-learn, and Streamlit.

---

## Project Overview

Customer churn — when a customer stops using a service — is a critical business problem. This project builds an end-to-end ML pipeline that:

- Loads and validates raw telecom customer data (7,043 records, 33 features)
- Cleans data: fixes types, drops ID/location columns, handles missing values
- Engineers features: average monthly charge, long-term customer flag
- Trains a Logistic Regression model with class balancing and standard scaling
- Serves predictions via an interactive Streamlit web app

---

## Project Structure

```
Customer_Churn/
│
├── data/
│   └── Telco_customer_churn.csv    # Raw dataset (IBM Telco)
│
├── models/                          # Generated after training
│   ├── churn_model.pkl              # Trained sklearn Pipeline
│   └── training_columns.pkl         # Saved column list for app alignment
│
├── src/
│   ├── data/
│   │   ├── load_data.py             # Load CSV and validate columns
│   │   └── preprocess_data.py       # Clean, fix types, handle nulls
│   ├── features/
│   │   └── feature_engineering.py  # Create features, one-hot encode
│   ├── models/
│   │   └── train.py                 # Split, train, evaluate, save
│   └── utils/
│       └── helpers.py               # Model save/load utilities
│
├── app/
│   └── app.py                       # Streamlit prediction web app
│
├── notebook/
│   └── EDA_Model.ipynb              # Exploratory data analysis
│
├── main.py                          # Pipeline entry point
├── requirements.txt
└── README.md
```

---

## Setup & Installation

```bash
# 1. Clone the repo
git clone https://github.com/your-username/customer-churn-prediction.git
cd customer-churn-prediction

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Running the Project

### Step 1 — Train the model
```bash
python main.py
```
Runs the full pipeline: loads data → preprocesses → engineers features → trains model → saves to `models/`.

### Step 2 — Launch the web app
```bash
streamlit run app/app.py
```
Opens an interactive UI where you can enter customer details and get a churn prediction with probability score.

---

## Dataset

**IBM Telco Customer Churn Dataset**
- 7,043 customers | 33 features | Binary classification (Churn: Yes/No)
- Key features: tenure, contract type, monthly charges, internet service, payment method

---

## Model Details

| Component      | Details                                      |
|----------------|----------------------------------------------|
| Algorithm      | Logistic Regression                          |
| Preprocessing  | StandardScaler (bundled in sklearn Pipeline) |
| Class balance  | `class_weight='balanced'` for imbalance      |
| Train/Test     | 80/20 stratified split                       |
| Saved format   | Pickle — scaler + model bundled together     |
| Test Accuracy  | ~73–75%                                      |

---

## Deployment (Streamlit Cloud)

1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io) and connect your GitHub
3. Set the main file path to: `app/app.py`
4. **Important:** The model is saved as a `.pkl` file. You must either:
   - Commit the trained `.pkl` files to GitHub, OR
   - Add a training step in `app.py` that runs on first launch

> Recommended: Run `python main.py` locally, commit `models/churn_model.pkl` and `models/training_columns.pkl` to the repo before deploying.

---

## Tech Stack

- **Python 3.9+**
- **pandas** — data loading and manipulation
- **scikit-learn** — ML pipeline, model training, evaluation
- **Streamlit** — interactive web app
- **matplotlib / seaborn** — visualization (used in notebook)
