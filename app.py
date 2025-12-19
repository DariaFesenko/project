from flask import Flask, request, jsonify
from flask_cors import CORS
from main import FraudDetectorMVP
import numpy as np
import pandas as pd

app = Flask(__name__)
CORS(app)

detector = FraudDetectorMVP()

@app.route("/")
def home():
    return "API OK"

@app.route("/check", methods=["POST"])
def check_transaction():
    data = request.get_json()
    time = data.get("time")
    amount = data.get("amount")
    simulate_attack = data.get("is_attack", False)

    if time is None or amount is None:
        return jsonify({"error": "Необхідно вказати time та amount"}), 400

    # 1. Формуємо V-ознаки
    if simulate_attack:
        v_features = list(np.random.normal(0, 1, 28)) 
        v_features[13] = -15.5  # V14 
        v_features[11] = -10.2  # V12
        v_features[9]  = -5.5   # V10
        v_features[3]  = 6.0    # V4 
    else:
        v_features = list(np.random.normal(0, 1, 28))

    # 2. DataFrame для моделі
    
    feature_names = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount']
    input_data = [time] + v_features + [amount]
    
    df = pd.DataFrame([input_data], columns=feature_names)

    # 3. Прогноз моделі
    try:
        probability = detector.model.predict_proba(df)[0][1]
        is_fraud = bool(probability > 0.3)
        
        return jsonify({
            "is_fraud": is_fraud,
            "risk_score": round(probability * 100, 2)
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)