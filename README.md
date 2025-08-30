# Delivery Delay Prediction

This project predicts the probability of delivery delays based on distance, vehicle type, and hour of day using a machine learning model.

## Project Structure
- `data-loader.py`: Generates synthetic delivery data and saves it as `deliveries.csv`.
- `preprocessing.py`: Preprocessing pipeline for the data.
- `train_model.py`: Trains a Random Forest model to predict delivery delays.
- `app.py`: FastAPI app to serve predictions via an API.
- `deliveries.csv`: Generated dataset.
- `models/`: Folder where the trained model is saved.

## How to Use
1. Generate data:
   ```bash
   python data-loader.py
   ```
2. Train the model:
   ```bash
   python train_model.py
   ```
3. Start the API server:
   ```bash
   python app.py
   ```
4. Make predictions by sending a POST request to `/predict` with the following parameters:
   - `distance_km` (float)
   - `vehicle_type` (string)
   - `hour_of_day` (int)

Example using `curl`:
```bash
curl -X POST "http://localhost:8000/predict" -H "Content-Type: application/json" -d '{"distance_km": 50, "vehicle_type": "van", "hour_of_day": 14}'
```

## Requirements
- Python 3.8+
- Install dependencies:
  ```bash
  pip install -r requirements.txt
  ```

## Authors
- Your Name
