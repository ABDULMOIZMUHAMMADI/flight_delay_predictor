import streamlit as st
import joblib
import numpy as np
from datetime import datetime

# -----------------------------
# Load Model & Scaler
# -----------------------------
model = joblib.load("best_model_xgb.joblib")
scaler = joblib.load("scaler_pipeline.joblib")

st.set_page_config(page_title="Flight Delay Prediction", layout="centered")

st.title("✈ Flight Delay Prediction App")
st.write("Enter flight details below")

# -----------------------------
# User Inputs
# -----------------------------

carrier = st.number_input("OP_UNIQUE_CARRIER (encoded value)", min_value=0)
origin = st.number_input("ORIGIN (encoded value)", min_value=0)
dest = st.number_input("DEST (encoded value)", min_value=0)

dep_delay = st.number_input("Departure Delay", value=0.0)
taxi_out = st.number_input("Taxi Out Time", value=0.0)
taxi_in = st.number_input("Taxi In Time", value=0.0)
distance = st.number_input("Distance", value=0.0)
carrier_delay = st.number_input("Carrier Delay", value=0.0)
weather_delay = st.number_input("Weather Delay", value=0.0)

flight_date = st.date_input("Flight Date")

# -----------------------------
# Prediction Logic
# -----------------------------

if st.button("Predict Delay"):

    # Date feature engineering (same as training)
    date_encoded = int(datetime.combine(flight_date, datetime.min.time()).timestamp())
    year = flight_date.year
    month = flight_date.month
    day = flight_date.day
    day_of_week = flight_date.weekday()
    is_weekend = 1 if day_of_week >= 5 else 0

    features = np.array([[
        carrier,
        origin,
        dest,
        dep_delay,
        taxi_out,
        taxi_in,
        distance,
        carrier_delay,
        weather_delay,
        date_encoded,
        year,
        month,
        day,
        day_of_week,
        is_weekend
    ]])

    features_scaled = scaler.transform(features)

    prediction = model.predict(features_scaled)[0]
    probability = model.predict_proba(features_scaled)[0][1]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error(f"⚠ Flight Delayed | Probability: {probability:.2f}")
    else:
        st.success(f"✅ Flight On Time | Probability of Delay: {probability:.2f}")