import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import joblib
import numpy as np
from sklearn.metrics import precision_recall_curve, auc, confusion_matrix, roc_curve
from sklearn.model_selection import train_test_split

def generate_visualizations():
    print("1. Завантаження даних та моделі...")
    try:
        df = pd.read_csv('creditcard.csv')
        model = joblib.load('fraud_detection_system.pkl')
        print("   Дані завантажено успішно.")
    except FileNotFoundError as e:
        print(f"   ПОМИЛКА: Не знайдено файл. {e}")
        return

    # Підготовка тестових даних
    X = df.drop('Class', axis=1)
    y = df['Class']
    # Важливо: random_state має збігатися з тим, на якому вчили, щоб тест був чесним
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Отримуємо ймовірності та передбачення
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)

    # --- 1. ГРАФІК ДИСБАЛАНСУ КЛАСІВ ---
    print("2. Генерація графіка дисбалансу класів...")
    plt.figure(figsize=(8, 6))
    count_classes = pd.value_counts(df['Class'], sort=True)
    ax = count_classes.plot(kind='bar', rot=0, color=['#1f77b4', '#d62728'])
    plt.title("Розподіл транзакцій (0 = Норма, 1 = Шахрайство)")
    plt.xlabel("Клас")
    plt.ylabel("Кількість (Логарифмічна шкала)")
    plt.yscale('log') # Логарифмічна шкала, бо шахраїв дуже мало
    
    # Додаємо підписи значень над стовпчиками
    for p in ax.patches:
        ax.annotate(str(p.get_height()), (p.get_x() * 1.005, p.get_height() * 1.005))
        
    plt.tight_layout()
    plt.savefig('1_class_distribution.png')
    print("   Збережено: 1_class_distribution.png")

    # --- 2. МАТРИЦЯ КОРЕЛЯЦІЙ ---
    print("3. Генерація матриці кореляцій...")
    plt.figure(figsize=(10, 8))
    # Беремо тільки основні колонки, бо V1-V28 їх забагато для однієї картинки
    sub_df = df[['Time', 'Amount', 'Class', 'V1', 'V2', 'V3', 'V4', 'V14']] 
    corr = sub_df.corr()
    sns.heatmap(corr, cmap='coolwarm_r', annot_kws={'size': 12}, annot=True, fmt=".2f")
    plt.title("Матриця кореляцій (вибрані ознаки)")
    plt.tight_layout()
    plt.savefig('2_correlation_matrix.png')
    print("   Збережено: 2_correlation_matrix.png")

    # --- 3. ВАЖЛИВІСТЬ ОЗНАК (FEATURE IMPORTANCE) ---
    print("4. Генерація графіка важливості ознак...")
    try:
        # Витягуємо модель з пайплайну
        rf_model = model.named_steps['classifier']
        # Формуємо імена колонок (Time, Amount оброблялись першими, потім V...)
        feature_names = ['Time', 'Amount'] + [f'V{i}' for i in range(1, 29)]
        importances = rf_model.feature_importances_
        
        fi_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
        fi_df = fi_df.sort_values(by='Importance', ascending=False).head(10) # Топ-10
        
        plt.figure(figsize=(10, 6))
        sns.barplot(x='Importance', y='Feature', data=fi_df, palette='viridis')
        plt.title('Топ-10 ознак, що впливають на виявлення шахрайства')
        plt.xlabel('Важливість (Feature Importance)')
        plt.tight_layout()
        plt.savefig('3_feature_importance.png')
        print("   Збережено: 3_feature_importance.png")
    except Exception as e:
        print(f"   Не вдалося побудувати Feature Importance: {e}")

    # --- 4. МАТРИЦЯ ПЛУТАНИНИ (CONFUSION MATRIX) ---
    print("5. Генерація матриці плутанини...")
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', annot_kws={"size": 16})
    plt.title('Матриця плутанини (Confusion Matrix)')
    plt.xlabel('Передбачено системою')
    plt.ylabel('Фактичний клас')
    plt.tight_layout()
    plt.savefig('4_confusion_matrix.png')
    print("   Збережено: 4_confusion_matrix.png")

    # --- 5. PRECISION-RECALL CURVE ---
    print("6. Генерація Precision-Recall кривої...")
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    pr_auc = auc(recall, precision)

    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, marker='.', label=f'Random Forest (AUC = {pr_auc:.3f})', color='purple')
    plt.xlabel('Recall (Повнота)')
    plt.ylabel('Precision (Точність)')
    plt.title('Precision-Recall Curve')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('5_precision_recall_curve.png')
    print("   Збережено: 5_precision_recall_curve.png")

    # --- 6. ROC CURVE ---
    print("7. Генерація ROC кривої...")
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC-крива')
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('6_roc_curve.png')
    print("   Збережено: 6_roc_curve.png")

    # --- 7. ГІСТОГРАМА РОЗПОДІЛУ РИЗИКІВ ---
    print("8. Генерація гістограми оцінки ризиків...")
    plt.figure(figsize=(10, 6))
    # Малюємо тільки для шахраїв і нормальних окремо, щоб бачити різницю
    sns.histplot(y_prob[y_test == 0], bins=50, color='blue', label='Нормальні', alpha=0.5, kde=True)
    sns.histplot(y_prob[y_test == 1], bins=50, color='red', label='Шахраї', alpha=0.5, kde=True)
    plt.yscale('log') # Логарифмічна, щоб побачити дрібні деталі
    plt.axvline(x=0.3, color='black', linestyle='--', label='Поріг (Threshold 0.3)')
    plt.title('Розподіл ймовірностей (Risk Score Distribution)')
    plt.xlabel('Ймовірність шахрайства (від 0 до 1)')
    plt.ylabel('Кількість транзакцій (Log scale)')
    plt.legend()
    plt.tight_layout()
    plt.savefig('7_risk_score_distribution.png')
    print("   Збережено: 7_risk_score_distribution.png")

    print("\nВсі графіки успішно згенеровано!")

if __name__ == "__main__":
    generate_visualizations()