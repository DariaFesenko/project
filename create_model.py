import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import RobustScaler
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    matthews_corrcoef,
    balanced_accuracy_score,
    f1_score
)


def train_and_evaluate_model():
    print("1. Завантаження даних...")
    try:
        df = pd.read_csv('creditcard.csv')
    except FileNotFoundError:
        print("ПОМИЛКА: Файл 'creditcard.csv' не знайдено.")
        return

    df.drop_duplicates(inplace=True)
    X = df.drop('Class', axis=1)
    y = df['Class']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("2. Балансування класів (SMOTE)...")
    smote = SMOTE(random_state=42)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

    print("3. Налаштування та тренування моделі...")
    preprocessor = ColumnTransformer(
        transformers=[('num', RobustScaler(), ['Time', 'Amount'])],
        remainder='passthrough'
    )

    model_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1))
    ])

    model_pipeline.fit(X_train_resampled, y_train_resampled)

    print("\n" + "=" * 40)
    print("4. ОЦІНКА ЕФЕКТИВНОСТІ МОДЕЛІ (Report)")
    print("=" * 40)

    y_pred = model_pipeline.predict(X_test)

    cm = confusion_matrix(y_test, y_pred)
    print(f"\nMatrice of Confusion:\n{cm}")
    print(f"Легальні (правильно): {cm[0][0]}, Помилкові тривоги: {cm[0][1]}")
    print(f"Шахраї (пропущено): {cm[1][0]}, Шахраї (спіймано): {cm[1][1]}")

    mcc = matthews_corrcoef(y_test, y_pred)
    bal_acc = balanced_accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print(f"\n--- КЛЮЧОВІ ПОКАЗНИКИ ---")
    print(f"MCC (Matthews Correlation):  {mcc:.4f} (Має бути > 0.8)")
    print(f"Balanced Accuracy:           {bal_acc:.4f} (Має бути > 0.9)")
    print(f"F1-Score:                    {f1:.4f}")

    print("\n--- ДЕТАЛЬНИЙ ЗВІТ ---")
    print(classification_report(y_test, y_pred))

    print("=" * 40)
    print("5. Збереження моделі...")
    joblib.dump(model_pipeline, 'fraud_detection_system.pkl')
    print("Файл готовий.")

if __name__ == "__main__":
    train_and_evaluate_model()