import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import pickle

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="🏦",
    layout="centered"
)

# --- LOAD ASSETS ---
@st.cache_resource
def load_model_and_scaler():
    try:
        model = tf.keras.models.load_model('churn_model.h5')
        with open('scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        return model, scaler
    except Exception as e:
        st.error(f"Error loading files: {e}. Please run train_model.py first.")
        return None, None

model, scaler = load_model_and_scaler()

# --- HEADER ---
st.title("🏦 Bank Customer Churn Prediction")
st.markdown("Use this ANN-powered tool to estimate the probability of a customer leaving the bank.")
st.divider()

# --- INPUT FORM ---
st.header("👤 Customer Information")

col1, col2 = st.columns(2)

with col1:
    credit_score = st.number_input("Credit Score", min_value=300, max_value=850, value=600)
    age = st.number_input("Age", min_value=18, max_value=100, value=40)
    tenure = st.slider("Tenure (Years)", 0, 10, 3)
    geography = st.selectbox("Geography", ["France", "Spain", "Germany"])

with col2:
    gender = st.selectbox("Gender", ["Male", "Female"])
    balance = st.number_input("Account Balance", min_value=0.0, value=60000.0)
    estimated_salary = st.number_input("Estimated Salary", min_value=0.0, value=50000.0)

st.header("🏦 Bank Activity")
col3, col4, col5 = st.columns(3)

with col3:
    num_of_products = st.slider("Number of Products", 1, 4, 1)
with col4:
    has_cr_card = st.radio("Has Credit Card?", ["Yes", "No"], horizontal=True)
with col5:
    is_active_member = st.radio("Is Active Member?", ["Yes", "No"], horizontal=True)

# --- PREPROCESSING LOGIC ---
# We must format the input exactly like the training data:
# Columns: CreditScore, Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary, Geography_Germany, Geography_Spain, Gender_Male

geography_germany = 1 if geography == 'Germany' else 0
geography_spain = 1 if geography == 'Spain' else 0
gender_male = 1 if gender == 'Male' else 0
has_cr_card_int = 1 if has_cr_card == "Yes" else 0
is_active_member_int = 1 if is_active_member == "Yes" else 0

input_data = pd.DataFrame({
    'CreditScore': [credit_score],
    'Age': [age],
    'Tenure': [tenure],
    'Balance': [balance],
    'NumOfProducts': [num_of_products],
    'HasCrCard': [has_cr_card_int],
    'IsActiveMember': [is_active_member_int],
    'EstimatedSalary': [estimated_salary],
    'Geography_Germany': [geography_germany],
    'Geography_Spain': [geography_spain],
    'Gender_Male': [gender_male]
})

# --- PREDICTION SECTION ---
st.divider()
predict_btn = st.button("🚀 Predict Churn Risk", type="primary", use_container_width=True)

if predict_btn:
    if model and scaler:
        # Scale the input
        input_scaled = scaler.transform(input_data)
        
        # Make prediction
        prediction_prob = model.predict(input_scaled)[0][0]
        prediction_perc = prediction_prob * 100
        
        # UI Logic for result
        if prediction_prob > 0.5:
            st.error(f"⚠️ High Churn Risk detected!")
            risk_color = "red"
        else:
            st.success(f"✅ Low Churn Risk detected.")
            risk_color = "green"
            
        # Display Gauge/Metrics
        col_res1, col_res2 = st.columns([1, 2])
        
        with col_res1:
            st.metric(label="Churn Probability", value=f"{prediction_perc:.2f}%")
        
        with col_res2:
            st.progress(int(prediction_perc))
            st.caption(f"The model estimates a **{prediction_perc:.1f}%** probability that this customer will exit.")
            
        # Optional: Show input data for verification
        with st.expander("See processed input data"):
            st.dataframe(input_data)
    else:
        st.warning("Model files not found. Please train the model first.")