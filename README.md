# ✈️ Flight Delay Predictor

A machine learning system that predicts whether a flight will be delayed by more than 15 minutes. The project covers the full pipeline — data processing, model training with MLflow experiment tracking, and dual deployment via a **FastAPI REST API** and a **Streamlit web app**.

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://python.org)
[![XGBoost](https://img.shields.io/badge/Model-XGBoost-orange)](https://xgboost.readthedocs.io)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-green)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)](https://streamlit.io)
[![MLflow](https://img.shields.io/badge/Tracking-MLflow-blue)](https://mlflow.org)

---

## 📌 Problem Statement

Flight delays cause billions in losses for airlines and passengers every year. This project builds a **binary classifier** that predicts flight delays using historical US domestic flight data, enabling proactive decision-making for airlines and travelers.

> **Delay Definition:** A flight is labelled **delayed (1)** if its arrival delay exceeds **15 minutes**, otherwise **on time (0)**.

---

## 🗂️ Project Structure

```
flight_delay_predictor/
│
├── flight.ipynb               # Full EDA, pipeline, model training & MLflow tracking
├── main.py                    # FastAPI REST API
├── app.py                     # Streamlit web application
├── requirements.txt           # Python dependencies
│
├── best_model_xgb.joblib      # Saved best XGBoost model
├── scaler_pipeline.joblib     # Fitted StandardScaler
├── airline_encoder.joblib     # LabelEncoder for airline codes
├── origin_encoder.joblib      # LabelEncoder for origin airports
├── dest_encoder.joblib        # LabelEncoder for destination airports
│
└── mlflow.db                  # MLflow experiment tracking database
```

---

## 📊 Dataset

| Property | Details |
|---|---|
| Source | US DOT Bureau of Transportation Statistics |
| File | `T_ONTIME_MARKETING.csv` |
| Target column | `ARR_DELAY` → binarized to `flight_delay` |
| Train / Test split | 80% / 20% (stratified) |

> **Note:** The dataset CSV is not included in the repository due to size. Download it from the [BTS On-Time Performance page](https://www.transtats.bts.gov/DL_SelectFields.aspx?gnoyr_VQ=FGJ).

---

## 🧠 Features Used

| # | Feature | Description |
|---|---|---|
| 1 | `OP_UNIQUE_CARRIER` | Airline carrier code (label-encoded) |
| 2 | `ORIGIN` | Departure airport (label-encoded) |
| 3 | `DEST` | Destination airport (label-encoded) |
| 4 | `DEP_DELAY` | Departure delay in minutes |
| 5 | `TAXI_OUT` | Taxi-out time (gate to runway) |
| 6 | `TAXI_IN` | Taxi-in time (runway to gate) |
| 7 | `DISTANCE` | Flight distance in miles |
| 8 | `CARRIER_DELAY` | Minutes of delay attributed to carrier |
| 9 | `WEATHER_DELAY` | Minutes of delay attributed to weather |
| 10 | `date_encoded` | Flight date as Unix timestamp |
| 11 | `year` | Year extracted from flight date |
| 12 | `month` | Month extracted from flight date |
| 13 | `day` | Day extracted from flight date |
| 14 | `day_of_week` | Day of week (0=Mon … 6=Sun) |
| 15 | `is_weekend` | 1 if Saturday or Sunday, else 0 |

---

## ⚙️ ML Pipeline

```
Raw CSV
  └─► Drop nulls
  └─► Date feature engineering (year, month, day, day_of_week, is_weekend, timestamp)
  └─► LabelEncoder  → OP_UNIQUE_CARRIER, ORIGIN, DEST
  └─► Binarize target: ARR_DELAY > 15 → flight_delay = 1
  └─► StandardScaler on all 15 feature columns
  └─► Stratified train/test split (80/20)
        └─► Model training & MLflow tracking
              └─► Best model saved as .joblib
```

---

## 🤖 Model Comparison

Three classifiers were trained and evaluated on the same preprocessed dataset:

| Model | Notes |
|---|---|
| Logistic Regression | Baseline linear model (`max_iter=1000`) |
| Random Forest | Ensemble of 100 decision trees |
| **XGBoost** ✅ | **Best model** — selected via F1-score & ROC-AUC |

### XGBoost Hyperparameter Search (via MLflow)

Three configurations were tracked:

| Run | `learning_rate` | `max_depth` | `n_estimators` |
|---|---|---|---|
| 1 | 0.05 | 4 | 100 |
| **2 ✅ Best** | **0.1** | **6** | **200** |
| 3 | 0.20 | 8 | 150 |

Metrics logged per run: **F1-score** and **ROC-AUC**.

---

## 📈 Evaluation Metrics

Models were evaluated using:
- **Accuracy** — overall correctness
- **Precision** — of predicted delays, how many are real
- **Recall** — of real delays, how many were caught
- **F1-Score** — harmonic mean of precision & recall
- **ROC-AUC** — discrimination ability across thresholds

---

## 🚀 Installation & Setup

**1. Clone the repository**
```bash
git clone https://github.com/ABDULMOIZMUHAMMADI/flight_delay_predictor.git
cd flight_delay_predictor
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Add the dataset**

Place `T_ONTIME_MARKETING.csv` in the project root directory.

**4. Train the model** *(skip if using pre-trained `.joblib` files)*

Open `flight.ipynb` and run all cells. This will:
- Process the data and engineer features
- Train and compare Logistic Regression, Random Forest, and XGBoost
- Track all runs with MLflow
- Save the best model and encoders as `.joblib` files

---

## 🌐 Running the FastAPI Backend

```bash
uvicorn main:app --reload
```

API will be available at `http://127.0.0.1:8000`

### Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Health check — confirms API is running |
| `GET` | `/health` | Returns `{"status": "OK"}` |
| `POST` | `/predict` | Predicts flight delay |

### Example Request

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "airline": "WN",
    "origin": "LAX",
    "dest": "JFK",
    "dep_delay": 10.0,
    "taxi_out": 15.0,
    "taxi_in": 8.0,
    "distance": 2475.0,
    "carrier_delay": 0.0,
    "weather_delay": 0.0,
    "flight_date": "2024-06-15"
  }'
```

### Example Response

```json
{
  "delay_prediction": 0,
  "delay_probability": 0.143,
  "model_version": "v1"
}
```

> **Interactive Docs:** Visit `http://127.0.0.1:8000/docs` for the auto-generated Swagger UI.

---

## 🖥️ Running the Streamlit App

```bash
streamlit run app.py
```

App will open at `http://localhost:8501`

The Streamlit interface lets you input flight details manually and get an instant delay prediction with probability score — no API calls required.

---

## 📦 Requirements

```
fastapi
uvicorn
pandas
numpy
scikit-learn
xgboost
joblib
mlflow
streamlit
```

Install all with:
```bash
pip install -r requirements.txt
```

---

## 🔬 MLflow Experiment Tracking

MLflow logs are stored locally in `mlflow.db`. To view the experiment dashboard:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open `http://127.0.0.1:5000` in your browser to compare runs, metrics, and parameters visually.

---

## 🗺️ Roadmap

- [ ] Add SHAP explainability for individual predictions
- [ ] Containerize with Docker
- [ ] Add more delay categories (NAS delay, security delay, late aircraft)
- [ ] Deploy to cloud (Railway / Render / HuggingFace Spaces)
- [ ] Add real-time flight data integration via aviation API

---

## 👤 Author

**Abdul Moiz Muhammadi**
- GitHub: [@abdulmoizmuhammadi](https://github.com/ABDULMOIZMUHAMMADI)
- LinkedIn: [linkedin.com/in/abdulmoizmuhammadi](https://linkedin.com/in/abdulmoizmuhammadi)
- Email: abmoizmuhammadi@gmail.com

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
