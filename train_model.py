import pandas as pd
import numpy as np
import joblib
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Load simulated data
df = pd.read_csv("deliveries.csv")

# Preprocessing
numeric_columns = ['distance_km', 'hour_of_day']
categorical_columns = ['vehicle_type']

preprocessor = ColumnTransformer([
    ('num', StandardScaler(), numeric_columns),
    ('cat', OneHotEncoder(), categorical_columns)
])

# Generate target variable (delayed: 1 if distance > 60km, else 0)
np.random.seed(42)
df['delayed'] = (df['distance_km'] > 60).astype(int)  # Simple rule

X = df.drop(columns=['delayed'])
y = df['delayed']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Use RandomForestClassifier for better performance on tabular data
pipeline = Pipeline([
    ('preprocessing', preprocessor),
    ('model', RandomForestClassifier(n_estimators=100, random_state=42))
])

pipeline.fit(X_train, y_train)

# Save the model in the models folder
os.makedirs("models", exist_ok=True)
joblib.dump(pipeline, 'models/delivery_model.pkl')
