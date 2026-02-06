from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import os
import logging
from flask_cors import CORS  # Optional

app = Flask(__name__)
CORS(app)  # Remove this if you're not using cross-origin requests

# Setup logging
logging.basicConfig(level=logging.INFO)

# Load the trained model
model_path = os.path.join('model', 'pred.pkl')
if not os.path.exists(model_path):
    raise FileNotFoundError("The model file 'pred.pkl' was not found in the 'model' directory.")

model = joblib.load(model_path)

# Mapping for prediction output
output_mapping = {
    1: "Good",
    2: "Moderate",
    3: "Poor",
    4: "Hazardous"
}

@app.route('/')
def home():
    try:
        return render_template('Air.html')
    except Exception as e:
        logging.error(f"Error loading Air.html: {e}")
        return "Internal Server Error", 500

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        if not data:
            return jsonify({'error': "No input data provided."}), 400

        required_keys = [
            'temperature', 'humidity', 'pm25', 'pm10',
            'no2', 'so2', 'co', 'proximity', 'populationDensity'
        ]
        missing_keys = [key for key in required_keys if key not in data]

        if missing_keys:
            return jsonify({'error': f"Missing keys: {', '.join(missing_keys)}"}), 400

        # Convert input
        input_data = pd.DataFrame([{
            'Temperature': float(data['temperature']),
            'Humidity': float(data['humidity']),
            'PM2.5': float(data['pm25']),
            'PM10': float(data['pm10']),
            'NO2': float(data['no2']),
            'SO2': float(data['so2']),
            'CO': float(data['co']),
            'Proximity_to_Industrial_Areas': float(data['proximity']),
            'Population_Density': int(data['populationDensity'])
        }])

        prediction = model.predict(input_data)
        category = int(prediction[0])
        output = output_mapping.get(category, "Unknown")

        logging.info(f"Prediction input: {data} | Output: {output}")

        return jsonify({'predictionOutput': output})
    
    except ValueError as ve:
        logging.error(f"Value error: {ve}")
        return jsonify({'error': f"Invalid input values. {str(ve)}"}), 400
    except Exception as e:
        logging.error(f"Unexpected error during prediction: {e}")
        return jsonify({'error': "An unexpected error occurred during prediction."}), 500

@app.errorhandler(404)
def not_found(e):
    return "404 Not Found: The requested resource was not found on the server.", 404

if __name__ == '__main__':
    app.run(debug=True)
