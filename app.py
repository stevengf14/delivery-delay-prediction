







from fastapi import FastAPI
import joblib
import pandas as pd
import os
from pathlib import Path

# Base directory: project folder
BASE_DIR = Path(__file__).resolve().parent

# Default model path
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "delivery_model.pkl"

# Allow override with environment variable
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(DEFAULT_MODEL_PATH)))

# Load the model
model = joblib.load(MODEL_PATH)
app = FastAPI()

@app.post("/predict")
def predict(distance_km: float, vehicle_type: str, hour_of_day: int):
    df = pd.DataFrame([[distance_km, vehicle_type, hour_of_day]],
                      columns=['distance_km', 'vehicle_type', 'hour_of_day'])
    result = model.predict_proba(df)[0][1]
    return {"delay_probability": round(float(result), 2)}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
