import joblib
import pandas as pd
import numpy as np


class FraudDetectorMVP:
    def __init__(self, model_path='fraud_detection_system.pkl'):
        self.model_path = model_path
        self.model = None
        self.load_system()

    def load_system(self):
        try:
            self.model = joblib.load(self.model_path)
            print(f"[INFO] Система завантажена з '{self.model_path}'")
        except FileNotFoundError:
            print(f"[ERROR] Файл моделі не знайдено! Спочатку запустіть create_model.py")

    def check_transaction(self, time, amount):
        if self.model is None:
            return {"error": "Система не завантажена"}

        v_features = list(np.random.normal(0, 1, 28))  # авто-генерація

        feature_names = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount']
        input_data = [time] + v_features + [amount]

        df = pd.DataFrame([input_data], columns=feature_names)

        prediction = self.model.predict(df)[0]
        probability = float(self.model.predict_proba(df)[0][1])

        threshold = 0.3
        is_fraud_detected = bool(probability > threshold)

        result = {
            "is_fraud": is_fraud_detected,
            "risk_score": round(probability * 100, 2),
            "message": "⚠️ УВАГА: Підозріла транзакція! (Блокування)"
                       if is_fraud_detected else "✅ Транзакція легітимна."
        }
        return result


if __name__ == "__main__":
    app = FraudDetectorMVP()

    print("\n--- СИМУЛЯЦІЯ ВХІДНИХ ДАНИХ ---")

    dummy_v_features = list(np.random.normal(0, 1, 28))

    print("\nПеревірка транзакції №1 (Сума: 50.00)...")
    decision = app.check_transaction(time=1000, amount=50.00, v_features=dummy_v_features)

    print(f"Результат: {decision['message']}")
    print(f"Ризик шахрайства: {decision['risk_score']}%")

    print("\nПеревірка транзакції №2 (Сума: 15000.00)...")
    decision_2 = app.check_transaction(time=4000, amount=15000.00, v_features=dummy_v_features)

    print(f"Результат: {decision_2['message']}")
    print(f"Ризик шахрайства: {decision_2['risk_score']}%")

    print("\nПеревірка транзакції №3 (Аномалія V14)...")

    fraud_v_features = [0.0] * 28

    fraud_v_features[13] = -20.0
    fraud_v_features[11] = -15.0
    fraud_v_features[3] = 10.0
    fraud_v_features[10] = 10.0

    fraud_v_features[0] = -5.0
    fraud_v_features[1] = 5.0

    decision_3 = app.check_transaction(time=120, amount=0.0, v_features=fraud_v_features)

    print(f"Результат: {decision_3['message']}")
    print(f"Ризик шахрайства: {decision_3['risk_score']}%")