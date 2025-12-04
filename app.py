from flask import Flask, render_template_string, request
import joblib
import os

app = Flask(__name__)

# Load model and scaler
model_path = "models/aqi_model.pkl"
scaler_path = "models/scaler.pkl"

if not os.path.exists(model_path):
    raise FileNotFoundError("Model file not found. Run train_model.py first.")

if not os.path.exists(scaler_path):
    raise FileNotFoundError("Scaler file not found. Run train_model.py first.")

model = joblib.load(model_path)
scaler = joblib.load(scaler_path)

# HTML template
html_page = """
<!DOCTYPE html>
<html>
<head>
    <title>Air Quality Prediction</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/css/bootstrap.min.css" rel="stylesheet">
    <style>
        body {
            background: linear-gradient(to right, #74ebd5, #ACB6E5);
            font-family: Arial, sans-serif;
            padding-top: 50px;
        }
        .card {
            padding: 30px;
            border-radius: 15px;
            box-shadow: 0 8px 16px rgba(0,0,0,0.3);
        }
        .prediction {
            margin-top: 20px;
            font-size: 22px;
            font-weight: bold;
            padding: 10px;
            border-radius: 10px;
        }
        .good { background-color: #4CAF50; color: white; }
        .moderate { background-color: #FFEB3B; color: black; }
        .unhealthy_sg { background-color: #FF9800; color: white; }
        .unhealthy { background-color: #F44336; color: white; }
        .very_unhealthy { background-color: #9C27B0; color: white; }
        .hazardous { background-color: #000000; color: white; }
    </style>
</head>
<body>
<div class="container">
    <div class="card mx-auto" style="max-width: 500px;">
        <h2 class="text-center mb-4">Air Quality Prediction</h2>
        <form method="POST">
            <input type="number" class="form-control" name="PM2_5" placeholder="PM2.5" step="0.01" required>
            <input type="number" class="form-control" name="PM10" placeholder="PM10" step="0.01" required>
            <input type="number" class="form-control" name="NO2" placeholder="NO2" step="0.01" required>
            <input type="number" class="form-control" name="SO2" placeholder="SO2" step="0.01" required>
            <input type="number" class="form-control" name="CO" placeholder="CO" step="0.01" required>
            <input type="number" class="form-control" name="O3" placeholder="O3" step="0.01" required>
            <input type="number" class="form-control" name="Temperature" placeholder="Temperature" step="0.01" required>
            <input type="number" class="form-control" name="Humidity" placeholder="Humidity" step="0.01" required>
            <button type="submit" class="btn btn-primary btn-block mt-2">Predict</button>
        </form>

        {% if prediction %}
            <div class="prediction {{ category_class }}">
                AQI: {{ prediction }} ({{ category }})
            </div>
        {% endif %}
    </div>
</div>
</body>
</html>
"""

# AQI Category Function
def get_aqi_category(aqi):
    if aqi <= 50:
        return "Good", "good"
    elif aqi <= 100:
        return "Moderate", "moderate"
    elif aqi <= 150:
        return "Unhealthy for Sensitive Groups", "unhealthy_sg"
    elif aqi <= 200:
        return "Unhealthy", "unhealthy"
    elif aqi <= 300:
        return "Very Unhealthy", "very_unhealthy"
    else:
        return "Hazardous", "hazardous"

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    category = None
    category_class = ""

    if request.method == "POST":
        PM2_5 = float(request.form["PM2_5"])
        PM10 = float(request.form["PM10"])
        NO2 = float(request.form["NO2"])
        SO2 = float(request.form["SO2"])
        CO = float(request.form["CO"])
        O3 = float(request.form["O3"])
        Temperature = float(request.form["Temperature"])
        Humidity = float(request.form["Humidity"])

        data = [[PM2_5, PM10, NO2, SO2, CO, O3, Temperature, Humidity]]

        # Scale input
        data_scaled = scaler.transform(data)

        # Predict AQI
        aqi = float(model.predict(data_scaled)[0])
        prediction = round(aqi, 2)

        category, category_class = get_aqi_category(prediction)

    return render_template_string(
        html_page,
        prediction=prediction,
        category=category,
        category_class=category_class
    )

if __name__ == "__main__":
    app.run(debug=True)