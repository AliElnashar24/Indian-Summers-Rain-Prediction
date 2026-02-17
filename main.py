from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import numpy as np
import pickle
import gzip
import os

# ---------------------------------------------------
# App Initialization
# ---------------------------------------------------

app = FastAPI(
    title="Rain Prediction API",
    description="Machine Learning API for predicting rain probability",
    version="1.0.0"
)

# ---------------------------------------------------
# Load Model & Features
# ---------------------------------------------------

try:
    # Load compressed model
    with gzip.open("rain_model.pkl.gz", "rb") as f:
        model = pickle.load(f)

    # Load feature order
    with open("rain_features.pkl", "rb") as f:
        feature_names = pickle.load(f)

except Exception as e:
    raise RuntimeError(f"Error loading model files: {e}")

# ---------------------------------------------------
# Request Schema
# ---------------------------------------------------

class RainInput(BaseModel):
    City_encoded: int
    tempmax: float
    tempmin: float
    temp: float
    dew: float
    humidity: float
    windspeed: float
    sealevelpressure: float
    visibility: float
    year: int
    month: int
    season: int
    tempavg: float
    feelslike_range: float
    feelslike_diff: float
    winddir_bucket: int
    cloud_category: int
    visibility_cat: int
    day_length: float
    sunrisehour: int
    sunsethour: int
    moon_cat: int
    temp_dew_diff: float
    pressure_trend: float

# ---------------------------------------------------
# Routes
# ---------------------------------------------------

@app.get("/")
def root():
    return {
        "message": "Rain Prediction API is running",
        "docs": "/docs"
    }

@app.get("/health")
def health_check():
    return {"status": "healthy"}

@app.post("/predict")
def predict(data: RainInput):
    try:
        # Ensure correct feature order
        input_data = np.array([[getattr(data, feature) for feature in feature_names]])

        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]

        return {
            "prediction": int(prediction),
            "rain_probability": round(float(probability), 4),
            "interpretation": "Rain Expected" if prediction == 1 else "No Rain Expected"
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ---------------------------------------------------
# Run Locally
# ---------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("main:app", host="0.0.0.0", port=port)
