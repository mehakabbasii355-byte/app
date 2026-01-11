
import streamlit as st
import numpy as np
import joblib

st.set_page_config(page_title="Titanic Survival Prediction", page_icon="🚢")

st.title("🚢 Titanic Survival Prediction App")

# ===============================
# Load Model & Tools
# ===============================
model = joblib.load("model/titanic_model.joblib")
scaler = joblib.load("model/scaler.joblib")
gender_encoder = joblib.load("model/gender_encoder.joblib")
embarked_encoder = joblib.load("model/embarked_encoder.joblib")

# ===============================
# User Inputs
# ===============================
pclass = st.selectbox("Passenger Class", [1, 2, 3])
gender = st.selectbox("Gender", ["male", "female"])
age = st.number_input("Age", min_value=0.0, max_value=100.0, value=30.0)
family = st.number_input("Family Members", min_value=0, max_value=10, value=0)
fare = st.number_input("Fare", min_value=0.0, value=30.0)
embarked = st.selectbox("Embarked Port", ["S", "C", "Q"])

# Encode inputs
gender = gender_encoder.transform([gender])[0]
embarked = embarked_encoder.transform([embarked])[0]

input_data = np.array([[pclass, gender, age, family, fare, embarked]])
input_scaled = scaler.transform(input_data)

# ===============================
# Prediction
# ===============================
if st.button("Predict Survival"):
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    if prediction == 1:
        st.success(f"🎉 Passenger Survived (Probability: {probability:.2f})")
    else:
        st.error(f"💀 Passenger Did Not Survive (Probability: {probability:.2f})")
