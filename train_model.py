# train_model.py

import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from xgboost import XGBRegressor
import joblib

# Create folder for models
os.makedirs('models', exist_ok=True)

# Load dataset
df = pd.read_csv('data/air_quality.csv')

# Drop missing rows
df = df.dropna()

# Features (change if your dataset has more)
features = ['PM2.5','PM10','NO2','SO2','CO','O3','Temperature','Humidity']

X = df[features]
y = df['AQI']

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# High accuracy model (XGBoost)
model = XGBRegressor(
    n_estimators=800,
    learning_rate=0.05,
    max_depth=10,
    subsample=0.9,
    colsample_bytree=0.9,
    gamma=0.1,
    reg_alpha=2,
    reg_lambda=2,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Predict
preds = model.predict(X_test)

# Evaluate model
mse = mean_squared_error(y_test, preds)
r2 = r2_score(y_test, preds)
accuracy_percent = r2 * 100  # Convert R² to %

# Print results
print("MSE:", mse)
print("R2 Score:", r2)
print("Accuracy (%):", accuracy_percent)

# Save model & scaler
joblib.dump(model, 'models/aqi_model.pkl')
joblib.dump(scaler, 'models/scaler.pkl')

# Save metrics to file
with open("models/metrics.txt", "w") as f:
    f.write(f"MSE: {mse}\n")
    f.write(f"R2 Score: {r2}\n")
    f.write(f"Accuracy (%): {accuracy_percent}\n")

print("\nModel, scaler, and metrics saved successfully!")