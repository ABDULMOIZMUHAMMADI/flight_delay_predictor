from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np
from datetime import datetime

app = FastAPI(title="Flight Delay Prediction API")

# Load saved artifacts
model = joblib.load("best_model_xgb.joblib")
scaler = joblib.load("scaler_pipeline.joblib")
airline_le = joblib.load("airline_encoder.joblib")
origin_le = joblib.load("origin_encoder.joblib")
dest_le = joblib.load("dest_encoder.joblib")

# Input Schema
class FlightInput(BaseModel):
    airline: str
    origin: str
    dest: str
    dep_delay: float
    taxi_out: float
    taxi_in: float
    distance: float
    carrier_delay: float
    weather_delay: float
    flight_date: str  # YYYY-MM-DD

def preprocess_input(data):

    # Encode categorical
    try:
        airline = airline_le.transform([data['airline']])[0]
        origin = origin_le.transform([data['origin']])[0]
        dest = dest_le.transform([data['dest']])[0]
    except:
        raise HTTPException(status_code=400, detail="Invalid airline/origin/dest value")

    # Date features
    flight_date = datetime.strptime(data['flight_date'], "%Y-%m-%d")
    date_encoded = int(flight_date.timestamp())
    year = flight_date.year
    month = flight_date.month
    day = flight_date.day
    day_of_week = flight_date.weekday()
    is_weekend = 1 if day_of_week >= 5 else 0

    features = np.array([[
        airline,
        origin,
        dest,
        data['dep_delay'],
        data['taxi_out'],
        data['taxi_in'],
        data['distance'],
        data['carrier_delay'],
        data['weather_delay'],
        date_encoded,
        year,
        month,
        day,
        day_of_week,
        is_weekend
    ]])

    return scaler.transform(features)

@app.get("/")
def home():
    return {"message": "Flight Delay Prediction API is Running 🚀"}

@app.post("/predict")
def predict(input: FlightInput):
    data = input.dict()
    X = preprocess_input(data)

    prediction = model.predict(X)[0]
    probability = model.predict_proba(X)[0][1]

    return {
        "delay_prediction": int(prediction),
        "delay_probability": round(float(probability), 3),
        "model_version": "v1"
    }

@app.get("/health")
def health_check():
    return {"status": "OK"}