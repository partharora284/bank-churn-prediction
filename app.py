import streamlit as st
import pandas as pd
import pickle
import numpy as np

# Set the page title
st.set_page_config(page_title="Bank Churn Predictor", page_icon="🏦")

# 1. Load your specific pkl files
@st.cache_resource
def load_assets():
    # Ensure these files are in the same folder as app.py
    model = pickle.load(open('xgb_model.pkl', 'rb'))
    scaler = pickle.load(open('scaler.pkl', 'rb'))
    return model, scaler

model, scaler = load_assets()

# 2. Header
st.title("🏦 Bank Customer Churn Predictor")
st.write("Enter customer details to predict if they will stay with the bank or leave.")
st.divider()

# 3. User Input Form
col1, col2 = st.columns(2)

with col1:
    credit_score = st.number_input("Credit Score", 300, 850, 650)
    geography = st.selectbox("Geography", ["France", "Germany", "Spain"])
    gender = st.selectbox("Gender", ["Female", "Male"])
    age = st.slider("Age", 18, 92, 30)
    tenure = st.slider("Tenure (Years)", 0, 10, 5)

with col2:
    balance = st.number_input("Balance ($)", 0.0, 250000.0, 50000.0)
    num_products = st.selectbox("Number of Products", [1, 2, 3, 4])
    has_card = st.radio("Has Credit Card?", ["Yes", "No"], horizontal=True)
    is_active = st.radio("Is Active Member?", ["Yes", "No"], horizontal=True)
    salary = st.number_input("Estimated Salary ($)", 0.0, 200000.0, 75000.0)

# 4. Processing and Prediction
if st.button("Predict Churn Risk", use_container_width=True):
    # This dictionary must match your training feature names exactly!
    input_data = {
        'CreditScore': credit_score,
        'Gender': 1 if gender == "Male" else 0, # Changed name to match error
        'Age': age,
        'Tenure': tenure,
        'Balance': balance,
        'NumOfProducts': num_products,
        'HasCrCard': 1 if has_card == "Yes" else 0,
        'IsActiveMember': 1 if is_active == "Yes" else 0,
        'EstimatedSalary': salary,
        'Geography_France': 1 if geography == "France" else 0, # Added per error
        'Geography_Germany': 1 if geography == "Germany" else 0,
        'Geography_Spain': 1 if geography == "Spain" else 0
    }
    
    # 5. Column Ordering
    # The order MUST match what the scaler saw at fit time
    column_order = [
        'CreditScore', 'Gender', 'Age', 'Tenure', 'Balance', 
        'NumOfProducts', 'HasCrCard', 'IsActiveMember', 'EstimatedSalary',
        'Geography_France', 'Geography_Germany', 'Geography_Spain'
    ]
    
    # Convert to DataFrame with strict column order
    input_df = pd.DataFrame([input_data])[column_order]
    
    # 6. Scaling
    input_scaled = scaler.transform(input_df)
    
    # 7. Model Prediction
    prediction = model.predict(input_scaled)
    probability = model.predict_proba(input_scaled)[0][1]

    # Show Results
    st.divider()
    if prediction[0] == 1:
        st.error(f"### Result: High Risk of Churn")
        st.write(f"Confidence: **{probability:.2%}**")
    else:
        st.success(f"### Result: Low Risk (Likely to Stay)")
        st.write(f"Retention Probability: **{1 - probability:.2%}**")